"""Train native NextTransformer mHC or Block AttnRes with fused CUDA kernels."""

from hashlib import sha256
from pathlib import Path


def install(trainer):
    from nexttransformer.runtime import residual_kernels

    native_build = trainer.build_model
    native_identity = trainer.software_identity
    native_parse = trainer.parse

    def build_model(config, device, seed):
        model = native_build(config, device, seed)
        return residual_kernels.attach(model)

    def software_identity(config, sparse_backend="reference"):
        record = native_identity(config, sparse_backend)
        package = Path(residual_kernels.__file__).parent
        digest = sha256()
        for path in sorted(package.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        record["residual_kernel_backend"] = "nanochat-triton-v1"
        record["residual_kernel_sha256"] = digest.hexdigest()
        return record

    def parse(argv=None):
        args = native_parse(argv)
        if args.formal:
            raise ValueError("BF16 residual kernels use research mode. Formal speedups require bitwise parity.")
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
