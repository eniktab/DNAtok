"""DNAtok: Bit-exact GPU-native tokenization across genomic foundation models."""
from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="dnatokenizer",
    version="2.1.0",
    url="https://github.com/eniktab/DNAtok",
    description="Bit-exact GPU-native tokenization across 16 genomic foundation-model families",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(where="src", include=["dnatok*", "dnatok_bpe_kernel*"]),
    py_modules=[
        "dna_tokenizer",
        "dnatok_cli",
        "dnatok_compat",
        "dnatok_lmm_bpe",
        "gputok_bpe_backend",
    ],
    package_dir={"": "src"},
    package_data={"dnatok_bpe_kernel": ["*.cu", "*.cuh", "*.h"]},
    include_package_data=True,
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4.0",
        "numpy>=1.26.0",
    ],
    extras_require={
        "hf": [
            "transformers>=4.45.0",
            "tokenizers>=0.20.0",
        ],
        "examples": [
            "transformers>=4.45.0",
            "tokenizers>=0.20.0",
            "biopython>=1.83",
            "pyfaidx>=0.8",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "dnatok=dnatok_cli:main",
        ],
    },
    keywords="genomics dna tokenization cuda bpe bioinformatics foundation-models",
)
