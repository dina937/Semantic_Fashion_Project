def _extract_product_id(image_path: str) -> str:
    """
    Build a unique ID for product + color variant.

    From a path like:
        .../data_processed/MEN/Denim/id_00000080/01_1_front.jpg
                                                  ^^---- color variant prefix

    Return: 'id_00000080_color01'

    This way, different color variants of the same product are
    treated as distinct items in search results.
    """
    product_dir = Path(image_path).parent.name        # 'id_00000080'
    filename    = Path(image_path).stem               # '01_1_front'

    # The first 2 characters of the filename are the color variant number
    color_prefix = filename.split("_")[0]             # '01'

    return f"{product_dir}_color{color_prefix}"