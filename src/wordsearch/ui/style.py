"""Qt adaptation of https://glass-theme.openai.chatgpt.site/."""

from PySide6.QtGui import QColor, QLinearGradient, QPainter


def paint_background(widget):
    gradient = QLinearGradient(0, 0, widget.width(), widget.height())
    colors = ("#23303a", "#20282f", "#1b242c") if widget.dark else (
        "#f0efea", "#e2e4e2", "#d5dcde")
    for position, color in zip((0, .5, 1), colors):
        gradient.setColorAt(position, QColor(color))
    with QPainter(widget) as painter:
        painter.fillRect(widget.rect(), gradient)


def glass_style(dark):
    ink, muted, line, edge, focus, error = (
        ("#f2f5f6", "#cbd6da", "#505d66", "#74838e", "#c2e1f3", "#ffb9b6")
        if dark else
        ("#20272c", "#48535c", "#b4c1ca", "#ffffff", "#354d5d", "#9d2525")
    )
    panel, field, selected, hover, primary = (
        ("rgba(15,22,28,38)", "rgba(98,121,136,42)", "#495d6b",
         "rgba(170,200,215,51)", "#42535e") if dark else
        ("rgba(255,255,255,68)", "rgba(255,255,255,85)", "#ffffff",
         "rgba(255,255,255,150)", "#354d5d")
    )
    return f"""
    QWidget {{ color: {ink}; font-size: 14px; }}
    QStackedWidget#root, QScrollArea, QWidget#setup {{ background: transparent; border: none; }}
    QFrame#card {{
        background: {panel}; border: 1px solid {line};
        border-top-color: {edge}; border-radius: 21px;
    }}
    QLabel {{ background: transparent; }}
    QLabel#brand {{ font-size: 19px; font-weight: 600; }}
    QLabel#title {{ font-size: 34px; font-weight: 600; }}
    QLabel#heading {{ font-size: 17px; font-weight: 600; }}
    QLabel#tag {{ color: {muted}; font-weight: 600; font-size: 13px; }}
    QLabel#muted {{ color: {muted}; font-size: 13px; }}
    QLabel#error {{ color: {error}; font-weight: 600; }}
    QPushButton, QLineEdit, QPlainTextEdit, QListWidget, QComboBox, QFrame#segments {{
        background: {field}; border: 1px solid {line}; border-top-color: {edge};
        border-radius: 12px; padding: 9px; selection-background-color: #485e6c;
        selection-color: white;
    }}
    QComboBox QAbstractItemView {{
        background: {"#25313b" if dark else "#ffffff"}; selection-background-color: #485e6c;
        selection-color: white; padding: 5px;
    }}
    QPushButton:checked {{ background: #326587; color: white; border-color: #92c9ea; }}
    QPushButton {{ padding: 9px 16px; border-radius: 18px; font-weight: 500; }}
    QFrame#segments {{ border-radius: 21px; padding: 0; }}
    QFrame#segments QPushButton {{
        background: transparent; border: 1px solid transparent;
        padding: 8px 6px; border-radius: 17px; color: {muted};
    }}
    QPushButton:hover, QFrame#segments QPushButton:hover {{ background: {hover}; }}
    QFrame#segments QPushButton:checked {{
        background: {selected}; border-color: {line}; border-top-color: {edge};
        color: {ink}; font-weight: 600;
    }}
    QPushButton#primary {{
        background: {primary}; color: #ffffff; border: 1px solid {edge};
        border-radius: 22px; padding: 12px 32px; font-size: 15px; font-weight: 600;
    }}
    QPushButton#primary:hover {{ background: #526977; }}
    QPushButton:disabled {{ color: {line}; background: transparent; }}
    QPushButton:focus, QFrame#segments QPushButton:focus, QPlainTextEdit:focus,
    QLineEdit:focus, QComboBox:focus {{ border-color: {focus}; }}
    QListWidget {{ padding: 5px; outline: none; background: transparent; }}
    QListWidget::item {{ padding: 7px; border-bottom: 1px solid {line}; }}
    QListWidget::item:selected {{ background: {hover}; color: {ink}; }}
    QTabBar::tab {{
        color: {muted}; padding: 8px 13px; border-radius: 15px;
        border: 1px solid transparent;
    }}
    QTabBar::tab:hover {{ background: {hover}; }}
    QTabBar::tab:selected {{ color: {ink}; background: {selected}; border-color: {edge}; }}
    QSplitter::handle {{ background: {line}; margin: 35px 5px; }}
    QSplitter::handle:hover {{ background: {focus}; }}
    QTextBrowser, QTableWidget {{
        background: {panel}; border-radius: 15px; border: 1px solid {line};
        padding: 10px; gridline-color: {line}; selection-background-color: #476ba1;
        selection-color: white;
    }}
    QHeaderView::section, QTableCornerButton::section {{
        background: {selected}; color: {ink}; border: none; padding: 3px;
    }}
    QScrollBar:vertical {{ width: 9px; background: transparent; }}
    QScrollBar::handle:vertical {{ background: {line}; border-radius: 4px; min-height: 24px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    """
