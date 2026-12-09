"""
Streamlit stub — provides no-op implementations so the original plugin
files can be imported in a Flask process without crash. Real UI is rebuilt
on top of Flask/Jinja2; this stub only allows `import streamlit as st` to
succeed when plugins are imported.

All `st.*` calls become no-ops. `st.session_state` is a thread-local dict
that survives across calls inside the same thread (so state can be used by
background workers); in Flask we use `flask.session` + a server-side job
store for real per-user state.
"""
import threading
import contextlib
import io


class _SessionState:
    _tls = threading.local()

    def _ensure(self):
        if not hasattr(self._tls, "data"):
            self._tls.data = {}
        return self._tls.data

    def __getitem__(self, k):
        return self._ensure()[k]

    def __setitem__(self, k, v):
        self._ensure()[k] = v

    def __delitem__(self, k):
        del self._ensure()[k]

    def __contains__(self, k):
        return k in self._ensure()

    def get(self, k, default=None):
        return self._ensure().get(k, default)

    def pop(self, k, *args):
        return self._ensure().pop(k, *args)

    def update(self, *args, **kwargs):
        self._ensure().update(*args, **kwargs)

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        try:
            return self._ensure()[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        if k.startswith("_"):
            object.__setattr__(self, k, v)
        else:
            self._ensure()[k] = v


session_state = _SessionState()


# -------- widget no-ops --------
def set_page_config(*args, **kwargs):
    pass


def markdown(*args, **kwargs):
    pass


def write(*args, **kwargs):
    pass


def caption(*args, **kwargs):
    pass


def text(*args, **kwargs):
    pass


def code(*args, **kwargs):
    pass


def info(*args, **kwargs):
    pass


def warning(*args, **kwargs):
    pass


def success(*args, **kwargs):
    pass


def error(*args, **kwargs):
    pass


def exception(e, *args, **kwargs):
    pass


def stop(*args, **kwargs):
    raise _StopException()


def rerun(*args, **kwargs):
    pass


def balloons(*args, **kwargs):
    pass


def empty(*args, **kwargs):
    return _NoOp()


def container(*args, **kwargs):
    return _NoOp()


def spinner(*args, **kwargs):
    @contextlib.contextmanager
    def _ctx(*a, **k):
        yield _NoOp()
    return _ctx()


def progress(*args, **kwargs):
    return _Progress()


def dataframe(*args, **kwargs):
    return _NoOp()


def data_editor(*args, **kwargs):
    return _NoOp()


def table(*args, **kwargs):
    return _NoOp()


def metric(*args, **kwargs):
    return _NoOp()


def scatter_chart(*args, **kwargs):
    return _NoOp()


def line_chart(*args, **kwargs):
    return _NoOp()


def plotly_chart(*args, **kwargs):
    return _NoOp()


def button(*args, **kwargs):
    return False


def download_button(*args, **kwargs):
    return False


def toggle(*args, **kwargs):
    return False


def checkbox(*args, **kwargs):
    return False


def radio(*args, **kwargs):
    return kwargs.get("index", 0)


def selectbox(*args, **kwargs):
    options = kwargs.get("options", args[1] if len(args) > 1 else [])
    if not options:
        return None
    if isinstance(options, range):
        return kwargs.get("index", 0)
    return options[kwargs.get("index", 0)]


def multiselect(*args, **kwargs):
    return kwargs.get("default", [])


def text_input(*args, **kwargs):
    return kwargs.get("value", "")


def text_area(*args, **kwargs):
    return kwargs.get("value", "")


def number_input(*args, **kwargs):
    return kwargs.get("value", kwargs.get("min_value", 0))


def slider(*args, **kwargs):
    return kwargs.get("value", kwargs.get("min_value", 0))


def file_uploader(*args, **kwargs):
    return None


def date_input(*args, **kwargs):
    return None


def time_input(*args, **kwargs):
    return None


def color_picker(*args, **kwargs):
    return "#000000"


def camera_input(*args, **kwargs):
    return None


def image(*args, **kwargs):
    return _NoOp()


def audio(*args, **kwargs):
    return _NoOp()


def video(*args, **kwargs):
    return _NoOp()


def expander(*args, **kwargs):
    @contextlib.contextmanager
    def _ctx(*a, **k):
        yield _NoOp()
    return _ctx()


def tabs(*args, **kwargs):
    n = len(args[0]) if args else 1
    return tuple(_NoOp() for _ in range(n))


def tab(*args, **kwargs):
    return _NoOp()


def columns(*args, **kwargs):
    if args:
        if isinstance(args[0], (list, tuple)):
            n = len(args[0])
        elif isinstance(args[0], int):
            n = args[0]
        else:
            n = 1
    else:
        n = 1
    return tuple(_NoOp() for _ in range(n))


def sidebar(*args, **kwargs):
    return _NoOp()


def popover(*args, **kwargs):
    @contextlib.contextmanager
    def _ctx(*a, **k):
        yield _NoOp()
    return _ctx()


def status(*args, **kwargs):
    @contextlib.contextmanager
    def _ctx(*a, **k):
        yield _StatusCtx()
    return _ctx()


def fragment(*args, **kwargs):
    def deco(fn):
        def wrapper(*a, **k):
            return fn(*a, **k)
        return wrapper
    if args and callable(args[0]):
        return deco(args[0])
    return deco


def cache_data(*args, **kwargs):
    def deco(fn):
        def wrapper(*a, **k):
            return fn(*a, **k)
        wrapper.clear = lambda: None
        return wrapper
    if args and callable(args[0]):
        return deco(args[0])
    return deco


def cache_resource(*args, **kwargs):
    def deco(fn):
        def wrapper(*a, **k):
            return fn(*a, **k)
        wrapper.clear = lambda: None
        return wrapper
    if args and callable(args[0]):
        return deco(args[0])
    return deco


def dialog(*args, **kwargs):
    def deco(fn):
        def wrapper(*a, **k):
            return fn(*a, **k)
        return wrapper
    if args and callable(args[0]):
        return deco(args[0])
    return deco


def toast(*args, **kwargs):
    pass


def set_option(*args, **kwargs):
    pass


def echo(*args, **kwargs):
    return _NoOp()


def help(*args, **kwargs):
    pass


def experimental_get_query_params(*args, **kwargs):
    return {}


def query_params(*args, **kwargs):
    return {}


def switch_page(*args, **kwargs):
    pass


class _NoOp:
    """A no-op container/widget stand-in."""

    def __enter__(self):
        return self

    def __exit__(self, *a, **k):
        return False

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        # Return a callable that returns a no-op for any attribute access
        def _missing(*a, **k):
            return self
        return _missing

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False


class _Progress:
    def progress(self, *a, **k):
        return self

    def empty(self, *a, **k):
        return self


class _StatusCtx:
    def update(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a, **k):
        return False


class _StopException(Exception):
    pass


# streamlit_option_menu stub
class _OptionMenu:
    def __init__(self, *a, **k):
        pass


def option_menu(*args, **kwargs):
    # The real option_menu returns the selected option name; default to first
    options = kwargs.get("options") or (args[1] if len(args) > 1 else [])
    return options[0] if options else None
