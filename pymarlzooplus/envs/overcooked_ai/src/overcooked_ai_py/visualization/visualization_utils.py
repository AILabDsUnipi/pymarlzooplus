from __future__ import annotations

from typing import Any, Sequence

from IPython.display import Image, display
from ipywidgets import IntSlider, interactive


def show_image_in_ipython(data: Any, *args: Any, **kwargs: Any) -> None:
    """Display image data or a path through IPython, forwarding image-constructor options.

    Args:
        data (Any): Serialized payload, image data, or trajectory mapping accepted by this
            utility; the caller determines its concrete schema.
        args (Any): Additional positional arguments forwarded to the wrapped implementation.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        None: No value is returned.
    """
    display(Image(data, *args, **kwargs))


def ipython_images_slider(
    image_pathes_list: Sequence[str], slider_label: str = "", first_arg: int = 0
) -> Any:
    """Return an interactive widget that displays the selected image path.

    The slider starts at zero; first_arg is retained in the interface but is not read.

    Args:
        image_pathes_list (Sequence[str]): Ordered image filenames shown by the notebook
            slider.
        slider_label (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control. Defaults to ``''``.
        first_arg (int): First display argument forwarded to the image widget helper.
            Defaults to ``0``. Accepted for interface compatibility; this implementation
            does not read it directly.

    Returns:
        Any: IPython interactive display/widget object provided by the installed notebook
            backend.
    """

    def display_f(**kwargs: Any) -> None:
        """Display the frame indexed by the slider value stored under its label.

        Args:
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        display(Image(image_pathes_list[kwargs[slider_label]]))

    return interactive(
        display_f, **{slider_label: IntSlider(min=0, max=len(image_pathes_list) - 1, step=1)}
    )


def show_ipython_images_slider(
    image_pathes_list: Sequence[str], slider_label: str = "", first_arg: int = 0
) -> None:
    """Display an interactive image slider in the current notebook output.

    The slider starts at zero; first_arg is retained in the interface but is not read.

    Args:
        image_pathes_list (Sequence[str]): Ordered image filenames shown by the notebook
            slider.
        slider_label (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control. Defaults to ``''``.
        first_arg (int): First display argument forwarded to the image widget helper.
            Defaults to ``0``. Accepted for interface compatibility; this implementation
            does not read it directly.

    Returns:
        None: No value is returned.
    """

    def display_f(**kwargs: Any) -> None:
        """Display the frame indexed by the slider value stored under its label.

        Args:
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        display(Image(image_pathes_list[kwargs[slider_label]]))

    display(
        interactive(
            display_f, **{slider_label: IntSlider(min=0, max=len(image_pathes_list) - 1, step=1)}
        )
    )
