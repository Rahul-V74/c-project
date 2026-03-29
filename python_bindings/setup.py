from pathlib import Path

from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent


extension = Extension(
    name="microvectordb._microvectordb",
    sources=[
        str(ROOT / "microvectordb" / "_microvectordb.cpp"),
        str(REPO_ROOT / "cpp_engine" / "src" / "distance.cpp"),
        str(REPO_ROOT / "cpp_engine" / "src" / "graph.cpp"),
        str(REPO_ROOT / "cpp_engine" / "src" / "storage.cpp"),
        str(REPO_ROOT / "cpp_engine" / "src" / "vectordb.cpp"),
    ],
    include_dirs=[str(REPO_ROOT / "cpp_engine" / "include")],
    language="c++",
    extra_compile_args=["-std=c++17"],
)


setup(
    name="microvectordb",
    version="0.1.0",
    description="Python bindings for the Micro VectorDB C++ engine",
    packages=["microvectordb"],
    package_dir={"": "."},
    ext_modules=[extension],
)
