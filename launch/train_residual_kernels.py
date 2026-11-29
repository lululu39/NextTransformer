"""Train native NextTransformer mHC or Block AttnRes with fused CUDA kernels."""

from hashlib import sha256
from pathlib import Path


def install(trainer, *, mhc_backend=None):
    from nexttransformer.runtime import residual_kernels

    backend = residual_kernels
    if mhc_backend == "automodel":
        from nexttransformer.runtime import nemo_mhc as backend
    elif mhc_backend == "megatron":
        from nexttransformer.runtime import megatron_mhc as backend
    elif mhc_backend is not None:
        raise ValueError(f"Unknown mHC backend {mhc_backend!r}")

    native_build = trainer.build_model
    native_identity = trainer.software_identity
    native_parse = trainer.parse

    def build_model(config, device, seed):
        model = native_build(config, device, seed)
        return backend.attach(model)

    def software_identity(config, sparse_backend="reference"):
        record = native_identity(config, sparse_backend)
        package = Path(residual_kernels.__file__).parent
        digest = sha256()
        paths = sorted(package.glob("*.py"))
        if mhc_backend:
            paths = [package / "sinkhorn.py", package.parent / "nemo_mhc.py"]
        if mhc_backend == "megatron":
            paths.extend(sorted(Path(backend.__file__).parent.glob("*.py")))
        for path in paths:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        record["residual_kernel_backend"] = (
            f"nemo-{mhc_backend}-mhc-v1" if mhc_backend else "nanochat-triton-v1"
        )
        record["residual_kernel_sha256"] = digest.hexdigest()
        return record

    def parse(argv=None):
        args = native_parse(argv)
        if args.formal:
            raise ValueError(
                "BF16 residual kernels use research mode. Formal speedups require bitwise parity."
            )
        return args

    trainer.parse = parse
    trainer.build_model = build_model
    trainer.software_identity = software_identity


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer

    install(trainer)
    trainer.main()
