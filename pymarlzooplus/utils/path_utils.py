from __future__ import annotations


def safe_path_component(label: str) -> str:
    """Encode a display label as one directory component on Windows and POSIX.

    Ordinary names and Unicode are preserved. Windows-reserved characters, percent
    signs, leading spaces, and trailing spaces/dots use percent escapes. Device names
    escape their first character, including when followed by an extension. Escaping
    percent itself keeps labels such as ``a:b``, ``a_b``, and ``a%3Ab`` distinct.

    Args:
        label (str): Experiment or environment display name, never a complete path.

    Returns:
        str: Nonempty single component with no separators or Windows-reserved name.
            The empty label becomes ``%``; literal percent becomes ``%25``. Filesystem
            case sensitivity and path-length limits still apply. The label is unchanged
            in configuration and metadata; directory and filename construction use this value.
    """
    if not label:
        return "%"

    devices = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    devices.update(prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³")
    device_name = label.lstrip(" ").split(".", 1)[0].rstrip(" ").upper() in devices
    leading_spaces = len(label) - len(label.lstrip(" "))
    trailing_start = len(label.rstrip(" ."))
    encoded = []
    for index, character in enumerate(label):
        if (
            character in '<>:"/\\|?*%'
            or ord(character) < 32
            or index < leading_spaces
            or index >= trailing_start
            or (device_name and index == 0)
        ):
            encoded.append("%{:02X}".format(ord(character)))
        else:
            encoded.append(character)
    return "".join(encoded)
