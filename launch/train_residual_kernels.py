"""Use upstream exact residual kernels for new CUDA runs and retain legacy NeMo resumes."""

import os
from hashlib import sha256
from pathlib import Path


def kernel_identity(backend):
    from nexttransformer.runtime import residual_kernels

    package = Path(residual_kernels.__file__).parent
    if backend == "nemo-automodel-mhc-v1":
        files = (package / "sinkhorn.py", package.parent / "nemo_mhc.py")
    elif backend == "nemo-attnres-triton-v1":
        files = (package / "attnres.py", package / "attnres_triton.py")
    else:
        raise ValueError(f"Unknown residual backend {backend!r}")
    digest = sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return {
        "residual_kernel_backend": backend,
        "residual_kernel_sha256": digest.hexdigest(),
    }


def _resume_software(checkpoint):
    """Read the checkpoint's backend before creating the optimizer, without loading its weights."""
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(checkpoint / "model.pt", map_location="meta", mmap=True, weights_only=True)
    return saved["state"]["software"]


def install(trainer):
    from nexttransformer.runtime import residual_kernels

    native_parse = trainer.parse
    native_build = trainer.build_model
    native_identity = trainer.software_identity
    native_load = trainer.load_checkpoint
    native_core = trainer.evaluate_core
    options = None
    identity = {}

    def parse(argv=None):
        nonlocal options
        options = native_parse(argv)
        return options

    def build_model(config, device, seed):
        nonlocal identity
        model = native_build(config, device, seed)
        identity = {}
        backend = residual_kernels.METHODS.get(config.method)
        if not backend or device.type != "cuda" or options.speedups:
            return model

        # The native trainer has resolved --resume auto to a path or None by now.
        # Limit the default to the residual operator so the backbone stays unchanged.
        from nexttransformer.runtime import speedups

        exact = "depth_attention" if config.method.startswith("attnres") else "hyper_connection"
        previous = _resume_software(options.resume) if options.resume is not None else None
        if previous is None or previous.get("speedups") == exact:
            speedups.install(exact)
            options.speedups = exact
        elif not options.formal and previous.get("residual_kernel_backend"):
            residual_kernels.attach(model)
            identity = kernel_identity(backend)
        return model

    def evaluate_core(model, *args, **kwargs):
        if identity.get("residual_kernel_backend") == "nemo-automodel-mhc-v1":
            import torch

            # CORE scores one variable-length example at a time. Keep the same
            # NeMo operators while avoiding static training-graph specialization.
            with torch.compiler.set_stance("force_eager"):
                return native_core(model, *args, **kwargs)
        if identity.get("residual_kernel_backend") == "nemo-attnres-triton-v1":
            from nexttransformer.runtime.residual_kernels.attnres_triton import _attn_res_fwd_kernel

            # The upstream tuner keys on token count. During serial per-rank
            # CORE, select its existing 2048-column, four-warp forward config.
            # With one candidate Triton launches the same JIT without timing.
            candidates = _attn_res_fwd_kernel.configs
            selected = next(c for c in candidates if c.kwargs["C"] == 2048 and c.num_warps == 4)
            _attn_res_fwd_kernel.configs = [selected]
            try:
                return native_core(model, *args, **kwargs)
            finally:
                _attn_res_fwd_kernel.configs = candidates
        return native_core(model, *args, **kwargs)

    def software_identity(config, sparse_backend="reference"):
        return native_identity(config, sparse_backend) | identity

    def load_checkpoint(*args, **kwargs):
        saved = native_load(*args, **kwargs)
        if identity.get("residual_kernel_backend") != "nemo-attnres-triton-v1":
            return saved
        previous = saved["state"]["software"]
        # The old AttnRes signature hashed both methods. Only migrate the exact
        # archived build when both retained files still match byte for byte.
        if (
            identity["residual_kernel_sha256"]
            == "798e50a81358de548f4e974f7bdc9cea511ddb0defbf202e3b9b1c931fb9d85e"
            and previous.get("residual_kernel_backend") == "nanochat-triton-v1"
            and previous.get("residual_kernel_sha256")
            == "83379498508c5939adcbd4f1c19cc3331df7d0bc9807f8d6e2104cc99c5759c9"
        ):
            previous.update(identity)
        return saved

    trainer.parse = parse
    trainer.build_model = build_model
    trainer.software_identity = software_identity
    trainer.load_checkpoint = load_checkpoint
    trainer.evaluate_core = evaluate_core


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer

    trainer.rank_kernel_caches(os.environ)
    install(trainer)
    trainer.main()
