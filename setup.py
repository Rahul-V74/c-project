from pathlib import Path

from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()

extension = Extension(
    name="microvectordb._microvectordb",
    sources=[
        rel(ROOT / "python_bindings" / "microvectordb" / "_microvectordb.cpp"),
        rel(ROOT / "cpp_engine" / "src" / "distance.cpp"),
        rel(ROOT / "cpp_engine" / "src" / "graph.cpp"),
        rel(ROOT / "cpp_engine" / "src" / "storage.cpp"),
        rel(ROOT / "cpp_engine" / "src" / "vectordb.cpp"),
    ],
    include_dirs=[rel(ROOT / "cpp_engine" / "include")],
    language="c++",
    extra_compile_args=["-std=c++17"],
)


setup(
    name="microvectordb",
    version="0.1.0",
    description="Python bindings for the Micro VectorDB C++ engine",
    packages=["microvectordb"],
    package_dir={"": "python_bindings"},
    ext_modules=[extension],
)
