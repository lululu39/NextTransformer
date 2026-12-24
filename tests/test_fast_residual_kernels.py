"""GPU comparisons to native BF16 rounding and native Sinkhorn iteration order."""
import pytest
import torch
from nexttransformer.models.backbone import norm
from nexttransformer.models.residual import depth_attention, sinkhorn_knopp, ManifoldHyperConnection

def relative(a,b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1.e-6))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA Triton kernels')
def test_router_and_depth_gradients():
    from nexttransformer.runtime.residual_kernels.attnres import DepthMix
    from nexttransformer.runtime.residual_kernels.sinkhorn import LogSinkhorn
    from nexttransformer.runtime import nemo_mhc as mhc
    device=torch.device('cuda',torch.cuda.current_device())
    rng=torch.Generator(device=device).manual_seed(711+device.index)
    def sample(shape,dtype=torch.float32):
        return torch.randn(shape,generator=rng,device=device).to(dtype)
    for scale in (1.,45.):
        x=(sample((1,93,4,4))*scale).requires_grad_()
        y=LogSinkhorn.apply(x,20);target=sinkhorn_knopp(x,20);g=sample(y.shape)
        torch.testing.assert_close(y,target,rtol=2e-4,atol=2e-5)
        dx,=torch.autograd.grad(y,x,g);ref,=torch.autograd.grad(target,x,g)
        torch.testing.assert_close(dx,ref,rtol=.002,atol=.00005)
    router=ManifoldHyperConnection(1536,4,0,.01,20).to(device)
    with torch.no_grad():
        router.reset_parameters()
        router.projection.copy_(sample(router.projection.shape)*.01)
        router.gates.copy_(torch.tensor([.2,-.4,.7],device=device))
    x=sample((1,35,4,1536),torch.bfloat16).requires_grad_()
    f=sample((1,35,1536),torch.bfloat16).requires_grad_()
    gq=sample(f.shape,torch.bfloat16);gy=sample(x.shape,torch.bfloat16)
    a,r,p=router.read(x);b=router.write(r,f,p)
    u,m,p=mhc.read(router,x);v=mhc.write(m,f,p)
    for l,t in ((a,u),(b,v)):assert relative(l,t)<.01
    args=[x,f,*router.parameters()]
    ref=torch.autograd.grad((a,b),args,(gq,gy))
    got=torch.autograd.grad((u,v),args,(gq,gy))
    for i,(l,t) in enumerate(zip(got,ref,strict=True)):
        assert torch.isfinite(l).all() and relative(l,t)<.025,(i,relative(l,t))
    # Exercise the empty history, partial group, full final history and nonzero queries.
    for entries in (0,3,8):
        sources=[sample((35,1536),torch.bfloat16).requires_grad_() for _ in range(entries+1)]
        q=(sample((1536,))*.025).requires_grad_()
        stack=torch.stack(sources[:-1],dim=1) if entries else sources[-1].new_empty((35,0,1536))
        y=DepthMix.apply(sources[-1],stack,torch.ones_like(q),q.to(torch.bfloat16))
        target=depth_attention(q,sources,[norm(s) for s in sources])
        grad=sample(y.shape,torch.bfloat16)
        assert relative(y,target)<.015,(entries,relative(y,target))
        ref=torch.autograd.grad(target,[*sources,q],grad)
        got=torch.autograd.grad(y,[*sources,q],grad)
        for i,(l,t) in enumerate(zip(got,ref,strict=True)):
            assert torch.isfinite(l).all() and relative(l,t)<.035,(entries,i,relative(l,t))


def test_fork_backend_selection_and_attnres_resume(monkeypatch, tmp_path):
    """The old shared fingerprint also belongs to retired mHC and cannot migrate it."""
    from types import SimpleNamespace
    from launch.train_residual_kernels import install
    from nexttransformer.runtime import residual_kernels, speedups

    legacy = {
        "residual_kernel_backend": "nanochat-triton-v1",
        "residual_kernel_sha256": "83379498508c5939adcbd4f1c19cc3331df7d0bc9807f8d6e2104cc99c5759c9",
    }
    def save(software):
        torch.save({"state": {"software": software}}, tmp_path / "model.pt")

    active = []
    monkeypatch.setattr(speedups, "install", active.append)
    attached = []
    monkeypatch.setattr(residual_kernels, "attach", attached.append)
    trainer = SimpleNamespace(
        parse=lambda argv: SimpleNamespace(formal="--formal" in argv, speedups="", resume=None),
        build_model=lambda config, device, seed: config.method,
        software_identity=lambda config, sparse_backend: {},
        evaluate_core=lambda *args, **kwargs: None,
        load_checkpoint=lambda: {"state": {"software": legacy.copy()}},
    )
    install(trainer)
    for method, selected in residual_kernels.METHODS.items():
        cfg = SimpleNamespace(method=method)
        exact = "depth_attention" if method.startswith("attnres") else "hyper_connection"
        for resume in (None, tmp_path):
            save({"speedups": exact})
            opts = trainer.parse([])
            opts.resume = resume
            trainer.build_model(cfg, torch.device("cuda"), 42)
            assert active.pop() == opts.speedups == exact
            assert trainer.software_identity(cfg) == {}
        save({"residual_kernel_backend": selected})
        trainer.parse([]).resume = tmp_path
        trainer.build_model(cfg, torch.device("cuda"), 42)
        assert attached[-1] == method
        identity = trainer.software_identity(cfg)
        assert identity["residual_kernel_backend"] == selected
        restored = trainer.load_checkpoint()["state"]["software"]
        assert restored == (identity if method.startswith("attnres") else legacy)

    count = len(attached)
    for method, flags in (("mhc", ["--formal"]), ("attnres_full_canon_abcd", []), ("residual_standard", [])):
        cfg = SimpleNamespace(method=method)
        trainer.parse(flags)
        trainer.build_model(cfg, torch.device("cuda"), 42)
        assert trainer.software_identity(cfg) == {}
    assert active == ["hyper_connection"]  # formal mHC also uses the exact operator
    cfg = SimpleNamespace(method="mhc")
    save({})
    trainer.parse([]).resume = tmp_path  # old native Torch run
    trainer.build_model(cfg, torch.device("cuda"), 42)
    trainer.parse([]).speedups = "exact"  # the native trainer installs explicit selections
    trainer.build_model(cfg, torch.device("cuda"), 42)
    trainer.parse([])
    trainer.build_model(cfg, torch.device("cpu"), 42)
    assert len(attached) == count and active == ["hyper_connection"]
