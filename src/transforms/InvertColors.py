class InvertColors:
    """Inverts the color of an image."""

    def __call__(self, img):
        return 1.0 - img

    def __repr__(self):
        return self.__class__.__name__