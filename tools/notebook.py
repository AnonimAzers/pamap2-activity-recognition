from io import BytesIO

from IPython.display import Image, display


def show_plot(figure):
    with BytesIO() as buffer:
        figure.savefig(buffer, format="png", dpi=105)
        display(Image(data=buffer.getvalue(), format="png"))
