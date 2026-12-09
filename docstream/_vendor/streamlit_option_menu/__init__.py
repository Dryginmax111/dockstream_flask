"""Stub for streamlit_option_menu package — provides a no-op option_menu."""
def option_menu(*args, **kwargs):
    options = kwargs.get("options") or (args[1] if len(args) > 1 else [])
    return options[0] if options else None
