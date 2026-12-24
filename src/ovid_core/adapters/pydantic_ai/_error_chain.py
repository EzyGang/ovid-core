def find_chained_error[Error: BaseException](error: BaseException | None, error_type: type[Error]) -> Error | None:
    while error is not None:
        if isinstance(error, error_type):
            return error
        error = error.__cause__ or error.__context__

    return None
