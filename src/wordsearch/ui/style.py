"""Shared desktop palette and controls."""


def theme(dark):
    bg, panel, well, ink, muted, line, accent, tint, hover, error, success = (
        ("#101524", "#192134", "#11192b", "#f2f5ff", "#adbad2", "#34405b",
         "#adaaff", "#303462", "#283553", "#ff9f9e", "#57debc")
        if dark else
        ("#f4f6fb", "#ffffff", "#f4f6fc", "#16223e", "#596884", "#dce2f0",
         "#5145cf", "#eeedff", "#e7ebfa", "#b62442", "#087961")
    )
    return f"""
    QWidget {{ color: {ink}; font-size: 14px; }}
    QStackedWidget#root, QWidget#setup, QDialog {{ background: {bg}; }}
    QScrollArea {{ background: transparent; border: 0; }}
    QFrame#card, QTextBrowser, QTableWidget {{
        background: {panel}; border: 1px solid {line}; border-radius: 16px;
    }}
    QLabel {{ background: transparent; }}
    QLabel#brand {{ font-size: 19px; font-weight: 700; }}
    QLabel#title {{ font-size: 30px; font-weight: 700; }}
    QLabel#heading {{ font-size: 17px; font-weight: 600; }}
    QLabel#tag, QLabel#step {{ color: {accent}; font-weight: 600; font-size: 13px; }}
    QLabel#step {{ background: {tint}; border-radius: 8px; padding: 5px 8px; }}
    QLabel#muted {{ color: {muted}; font-size: 13px; }}
    QLabel#error {{ color: {error}; font-weight: 600; }}
    QLabel#success {{ color: {success}; font-weight: 600; }}
    QPushButton, QLineEdit, QPlainTextEdit, QListWidget, QComboBox {{
        background: {panel}; border: 1px solid {line}; border-radius: 9px;
        padding: 9px; selection-background-color: #5145cf; selection-color: white;
        placeholder-text-color: {muted};
    }}
    QComboBox QAbstractItemView {{
        background: {panel}; selection-background-color: #5145cf;
        selection-color: white; padding: 5px;
    }}
    QPushButton {{ padding: 9px 14px; font-weight: 500; }}
    QPushButton:hover, QFrame#segments QPushButton:hover {{ background: {hover}; color: {accent}; }}
    QPushButton:checked, QPushButton#example {{ background: {tint}; color: {accent}; border-color: {tint}; }}
    QPushButton#example:hover {{ border-color: {accent}; }}
    QFrame#segments {{ background: {well}; border-radius: 10px; }}
    QFrame#segments QPushButton {{
        background: transparent; border: 1px solid transparent;
        padding: 7px 4px; border-radius: 8px; color: {muted};
    }}
    QFrame#segments QPushButton:checked {{
        background: {panel}; border-color: {line}; color: {accent}; font-weight: 600;
    }}
    QPushButton#primary {{
        background: #5746d9; color: white; border: 1px solid #5746d9;
        border-radius: 11px; padding: 12px 26px; font-size: 15px; font-weight: 600;
    }}
    QPushButton#primary:hover {{ background: #4736bd; }}
    QPushButton:pressed, QPushButton#primary:pressed {{ background: #3829a3; color: white; }}
    QPushButton:disabled, QPushButton#primary:disabled {{ color: {muted}; background: {well}; border-color: {line}; }}
    QPushButton:focus, QFrame#segments QPushButton:focus, QPlainTextEdit:focus,
    QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
    QPushButton#drop {{ background: {well}; border: 1px dashed {accent}; color: {accent}; font-weight: 600; }}
    QPushButton#drop:hover, QPushButton#drop:focus {{ background: {tint}; border-style: solid; }}
    QListWidget {{ padding: 4px; outline: none; }}
    QListWidget::item {{ padding: 7px; border-radius: 6px; }}
    QListWidget::item:hover {{ background: {well}; }}
    QListWidget::item:selected {{ background: {tint}; color: {accent}; }}
    QTabBar::tab {{ color: {muted}; padding: 9px 12px; border-radius: 8px; }}
    QTabBar::tab:hover {{ background: {hover}; }}
    QTabBar::tab:selected {{ color: {accent}; background: {tint}; font-weight: 600; }}
    QSplitter::handle {{ background: {line}; margin: 35px 5px; }}
    QSplitter::handle:hover {{ background: {accent}; }}
    QTextBrowser, QTableWidget {{
        padding: 10px; gridline-color: {line}; selection-background-color: #5145cf;
        selection-color: white;
    }}
    QHeaderView::section, QTableCornerButton::section {{
        background: {well}; color: {ink}; border: none; padding: 3px;
    }}
    QProgressBar {{ border: none; border-radius: 3px; background: {line}; }}
    QProgressBar::chunk {{ border-radius: 3px; background: #18b18a; }}
    QScrollBar:vertical {{ width: 9px; background: transparent; }}
    QScrollBar::handle:vertical {{ background: {line}; border-radius: 4px; min-height: 24px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    """
