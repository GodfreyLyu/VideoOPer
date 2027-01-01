from matte_draft.mask_coverage import measure_coverage
from matte_draft.mask_folder import folder_that_appears_complete, write_mask
from shared.picture_size import pictures_of_one_size
from vision.foreground_matte import find_foreground_mattes


def draft_masks(source, numbers, size, folder):
    masks = find_foreground_mattes(pictures_of_one_size(source, numbers, size), size)
    coverages = []
    with folder_that_appears_complete(folder) as unfinished:
        for number, mask in zip(numbers, masks, strict=True):
            write_mask(unfinished, number, mask)
            coverages.append(measure_coverage(number, mask))
    return coverages
