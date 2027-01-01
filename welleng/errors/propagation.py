"""The propagation modes of an error term, and the one place they are read.

ISCWSA Definition of the ISCWSA Error Model, Rev 5, table of propagation modes:
Random, Systematic, Well by Well and Global.
"""

#: The modes, as :class:`welleng.error.ErrorModel` holds them.
PROPAGATION_MODES = ("random", "systematic", "well", "global")

_ALIASES = {
    "r": "random",
    "s": "systematic",
    "w": "well",
    "g": "global",
    # an earlier name for the workbooks' letter W
    "within_pad": "well",
}


def source_keys(names):
    """The error sources that ``names`` stand for, for matching two tool models.

    Sources of one name are one source, in capitals or not: a COMPASS file
    writes ``decg`` where the packaged models write ``DECG``.

    Parameters
    ----------
    names : iterable of str
        The term names of one tool model.

    Returns
    -------
    dict
        Each name's key, equal for names that differ only by capitals. A model
        that itself holds two such names keeps them apart: each is its own key.
    """
    names = list(names)
    folded = [str(n).casefold() for n in names]
    return {n: f if folded.count(f) == 1 else n for n, f in zip(names, folded)}


def propagation_mode(mode, term=None):
    """The propagation mode a tool model states, as one of ``PROPAGATION_MODES``.

    Parameters
    ----------
    mode : str
        A mode's name (``"Random"``, ``"Systematic"``, ``"Well"``,
        ``"Global"``) or its workbook letter (``R``, ``S``, ``W``, ``G``), in
        any case. ``"within_pad"`` is read as ``"well"``.
    term : str, optional
        The error term's name, for the message of a refusal.

    Returns
    -------
    str
        ``"random"``, ``"systematic"``, ``"well"`` or ``"global"``.

    Raises
    ------
    ValueError
        If ``mode`` is none of these. How a term correlates between stations
        sets the size of the uncertainty, so an unknown mode is not guessed.
    """
    key = mode.strip().lower() if isinstance(mode, str) else mode
    if key in PROPAGATION_MODES:
        return key
    if isinstance(key, str) and key in _ALIASES:
        return _ALIASES[key]
    where = f"Error term {term!r}: " if term is not None else ""
    raise ValueError(
        f"{where}unknown propagation mode {mode!r}; expected 'Random', "
        "'Systematic', 'Well' or 'Global'."
    )
