"""Train native mHC with NeMo AutoModel or Megatron Core stream operators."""

import argparse
import sys


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer
    from launch.train_residual_kernels import install

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--mhc-kernel", choices=("automodel", "megatron"), default="automodel"
    )
    options, native_args = parser.parse_known_args()
    sys.argv[1:] = native_args
    install(trainer, mhc_backend=options.mhc_kernel)
    trainer.main()
