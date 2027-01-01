from shared.errors import Stop


def picture_size(picture):
    return picture.shape[1], picture.shape[0]


def describe_size(size):
    return f"{size[0]}x{size[1]}"


def pictures_of_one_size(pictures, numbers, size):
    for number, picture in zip(numbers, pictures.pictures(numbers), strict=True):
        if picture_size(picture) != size:
            found = describe_size(picture_size(picture))
            raise Stop(f"picture {number} is {found}, but picture {numbers[0]} is {describe_size(size)}")
        yield picture
