from silent_export.picture_pipe import encode_pictures, raw_picture_command

BT709_YUV420P = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
WITHOUT_LOSS = ("-c:v", "libx264", "-preset", "ultrafast", "-qp", "0")


def write_reference(file, size, pictures):
    command = [*raw_picture_command(size, 30), "-vf", BT709_YUV420P, *WITHOUT_LOSS, str(file)]
    encode_pictures(command, pictures)
