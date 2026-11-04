"""Ошибки программы встраивания ЦВЗ.

Каждая ошибка имеет идентификатор (например, DWM:fileNotFound) и сообщение,
где указаны файл и причина.
"""


class DWMError(Exception):
    """Ошибка программы с идентификатором ident."""

    def __init__(self, ident, message):
        super().__init__('%s: %s' % (ident, message))
        self.ident = ident
