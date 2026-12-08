"""IPython display helpers for single images and interactive trajectory-frame sliders."""

from IPython.display import Image, display
from ipywidgets import IntSlider, interactive


def show_image_in_ipython(data, *args, **kwargs):
    """Display image data or a path through IPython, forwarding image-constructor options."""
    display(Image(data, *args, **kwargs))


def ipython_images_slider(image_pathes_list, slider_label="", first_arg=0):
    """Return an interactive widget that displays the selected image path.

    The slider starts at zero; first_arg is retained in the interface but is not read.
    """

    def display_f(**kwargs):
        """Display the frame indexed by the slider value stored under its label."""
        display(Image(image_pathes_list[kwargs[slider_label]]))

    return interactive(
        display_f, **{slider_label: IntSlider(min=0, max=len(image_pathes_list) - 1, step=1)}
    )


def show_ipython_images_slider(image_pathes_list, slider_label="", first_arg=0):
    """Display an interactive image slider in the current notebook output.

    The slider starts at zero; first_arg is retained in the interface but is not read.
    """

    def display_f(**kwargs):
        """Display the frame indexed by the slider value stored under its label."""
        display(Image(image_pathes_list[kwargs[slider_label]]))

    display(
        interactive(
            display_f, **{slider_label: IntSlider(min=0, max=len(image_pathes_list) - 1, step=1)}
        )
    )
