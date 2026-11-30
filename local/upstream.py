# 按路径加载章节脚本（experiments/<章>/），保留原文件、数据路径和参数默认值。
#
# 章节脚本使用 `from data import ...` 这类同目录裸文件名导入。本模块用一次性的
# `MetaPathFinder` 把这些名字解析到指定章节目录，不修改 sys.path。
#
# `load_module` 只返回模块对象，是否调用章节脚本里的远程服务由调用方决定。
# 章节脚本在模块顶层 `import pytrio as trio`，缺少该包时在这里给出安装提示。

from __future__ import annotations

import argparse
import sys
import threading
from contextlib import contextmanager
from importlib import abc, util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "238bc688ca7d5c994c580f732ee9c2c92483bd20"

_PYTRIO_HINT = (
    "缺少 pytrio：请从仓库根目录执行 `uv sync --project local --locked`，"
    "再用 `uv run --project local` 启动本地入口。"
)

_LOCK = threading.RLock()
_MODULES: dict[tuple[str, str], ModuleType] = {}
_SIBLINGS: dict[str, dict[str, ModuleType]] = {}


def _chapter_path(chapter: str) -> Path:
    """返回 experiments 下的直接子目录；章节未知或路径越界时抛出异常。"""
    path = (ROOT / "experiments" / chapter).resolve()
    if path.parent != ROOT / "experiments" or not path.is_dir():
        raise ValueError(f"未知章节：{chapter}")
    return path


def _sibling_names(directory: Path) -> dict[str, bool]:
    """本章目录下的裸模块名 -> 是否为包。"""
    names = {path.stem: False for path in directory.glob("*.py")}
    names.update(
        {
            path.name: True
            for path in directory.iterdir()
            if path.is_dir() and (path / "__init__.py").is_file()
        }
    )
    return names


class _ChapterFinder(abc.MetaPathFinder):
    """把 ``import <本章同名模块>`` 解析到章节目录，取代 sys.path 注入。"""

    def __init__(self, directory: Path, siblings: dict[str, bool]):
        """保存章节目录及同级模块的类型，供后续解析导入。"""
        self._directory = directory
        self._siblings = siblings

    def find_spec(self, fullname, path=None, target=None):
        """为章节内的同级模块返回导入说明，其他模块交给后续查找器。"""
        if "." in fullname:
            return None
        is_package = self._siblings.get(fullname)
        if is_package is None:
            return None
        location = self._directory / (fullname + ("/__init__.py" if is_package else ".py"))
        if not location.is_file():
            return None
        return util.spec_from_file_location(
            fullname,
            location,
            submodule_search_locations=(
                [str(location.parent)] if is_package else None
            ),
        )


@contextmanager
def _chapter_imports(chapter: str, directory: Path):
    """临时把本章裸文件名导入接到章节目录；退出后恢复原 sys.modules。"""
    names = _sibling_names(directory)
    finder = _ChapterFinder(directory, names)
    with _LOCK:
        previous = {
            name: module
            for name, module in sys.modules.items()
            if name.split(".")[0] in names
        }
        for name in previous:
            sys.modules.pop(name, None)
        sys.modules.update(_SIBLINGS.get(chapter, {}))
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            loaded = {
                name: module
                for name, module in sys.modules.items()
                if name.split(".")[0] in names
            }
            _SIBLINGS[chapter] = loaded
            for name in loaded:
                sys.modules.pop(name, None)
            sys.modules.update(previous)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)


@contextmanager
def original_imports(chapter: str):
    """只在调用章节脚本延迟导入的函数时使用此上下文。

    与 ``load_module`` 使用同一套一次性 finder：期间 ``from data import ...``
    解析到章节目录，退出后恢复原 ``sys.modules``，两个章节不会串用同名模块。
    """
    with _chapter_imports(chapter, _chapter_path(chapter)):
        yield


def _rethrow_missing(error: ModuleNotFoundError):
    """缺少 PyTRIO 时附上安装说明，其余导入异常原样抛出。"""
    missing = (error.name or "").split(".")[0]
    if missing in {"pytrio", "trio"}:
        raise ModuleNotFoundError(_PYTRIO_HINT, name=error.name) from error
    raise error


def load_module(chapter: str, filename: str) -> ModuleType:
    """按路径加载一份章节脚本；不修改 sys.path，也不建立 PyTRIO 客户端。"""
    key = (chapter, filename)
    with _LOCK:
        if key in _MODULES:
            return _MODULES[key]
        directory = _chapter_path(chapter)
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file() or path.suffix != ".py":
            raise ValueError(f"章节脚本不存在：{chapter}/{filename}")
        cached = _SIBLINGS.get(chapter, {}).get(path.stem)
        if cached is not None and Path(cached.__file__).resolve() == path:
            _MODULES[key] = cached
            return cached
        module_name = "_upstream_" + chapter.replace("-", "_") + "_" + path.stem.replace("-", "_")
        spec = util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(str(path))
        module = util.module_from_spec(spec)
        sys.modules[module_name] = module  # dataclass 在定义时查询自己的模块。
        try:
            with _chapter_imports(chapter, directory):
                spec.loader.exec_module(module)
        except ModuleNotFoundError as error:
            sys.modules.pop(module_name, None)
            _rethrow_missing(error)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        _MODULES[key] = module
        return module


def parse_original_args(module, add_arguments=None, argv=None):
    """在章节脚本的 parser 上增加本地选项，保留其默认值和参数校验。

    ``add_arguments`` 收到的就是章节脚本自己构建的 parser，因此新选项与原选项
    共享同一份默认值与帮助文本；返回值是 ``module.parse_args()`` 的结果。
    """
    with _LOCK:
        original = argparse.ArgumentParser.parse_args
        parser_thread = threading.get_ident()

        def parse(parser, args=None, namespace=None):
            """注册本地选项，再用原解析器处理显式传入或章节默认的参数。"""
            if threading.get_ident() != parser_thread:
                return original(parser, args, namespace)
            if add_arguments is not None:
                add_arguments(parser)
            return original(parser, argv if argv is not None else args, namespace)

        argparse.ArgumentParser.parse_args = parse
        try:
            return module.parse_args()
        finally:
            argparse.ArgumentParser.parse_args = original
