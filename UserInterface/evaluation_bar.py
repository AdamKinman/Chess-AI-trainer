"""Evaluation bar widget for displaying position evaluations."""

from PySide6 import QtCore, QtGui, QtWidgets


class EvaluationBar(QtWidgets.QWidget):
    """A vertical bar showing the evaluation from White's perspective.
    
    +1.0 = White winning (bottom)
    0.0 = Equal (middle)
    -1.0 = Black winning (top)
    """
    
    def __init__(self, label: str = "", parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._evaluation = 0.0  # -1.0 to +1.0
        self._label_text = label
        
        self.setMinimumSize(60, 400)
        self.setMaximumWidth(100)
        
        # Colors
        self._white_color = QtGui.QColor(240, 240, 240)
        self._black_color = QtGui.QColor(60, 60, 60)
        self._border_color = QtGui.QColor(100, 100, 100)
    
    def set_evaluation(self, value: float):
        """Set evaluation value (-1.0 to +1.0).
        
        Args:
            value: Evaluation from White's perspective.
                   +1.0 = White winning, -1.0 = Black winning
        """
        self._evaluation = max(-1.0, min(1.0, value))
        self.update()
    
    def get_evaluation(self) -> float:
        """Get current evaluation value."""
        return self._evaluation
    
    def paintEvent(self, event: QtGui.QPaintEvent):
        """Draw the evaluation bar."""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        
        # Get drawing area
        rect = self.rect()
        bar_rect = rect.adjusted(10, 30, -10, -10)
        
        # Draw border
        painter.setPen(QtGui.QPen(self._border_color, 2))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(bar_rect)
        
        # Calculate split point (0.0 eval is at middle)
        # eval = +1.0 -> white_height = full (bottom), black_height = 0 (top)
        # eval = 0.0 -> white_height = half, black_height = half
        # eval = -1.0 -> white_height = 0, black_height = full
        white_ratio = (self._evaluation + 1.0) / 2.0  # 0.0 to 1.0
        split_y = bar_rect.bottom() - bar_rect.height() * white_ratio

        # Draw black portion (top)
        if white_ratio < 1.0:
            black_rect = QtCore.QRectF(
                bar_rect.left() + 1,
                bar_rect.top() + 1,
                bar_rect.width() - 2,
                split_y - bar_rect.top() - 1
            )
            painter.fillRect(black_rect, self._black_color)

        # Draw white portion (bottom)
        if white_ratio > 0.0:
            white_rect = QtCore.QRectF(
                bar_rect.left() + 1,
                split_y,
                bar_rect.width() - 2,
                bar_rect.bottom() - split_y - 1
            )
            painter.fillRect(white_rect, self._white_color)
        
        # Draw center line (0.0 evaluation)
        center_y = bar_rect.top() + bar_rect.height() / 2
        painter.setPen(QtGui.QPen(QtGui.QColor(150, 150, 150), 1, QtCore.Qt.DashLine))
        painter.drawLine(
            QtCore.QPointF(bar_rect.left(), center_y),
            QtCore.QPointF(bar_rect.right(), center_y)
        )
        
        # Draw label at top
        if self._label_text:
            painter.setPen(QtGui.QColor(0, 0, 0))
            font = painter.font()
            font.setPointSize(9)
            painter.setFont(font)
            
            label_rect = QtCore.QRect(rect.left(), rect.top(), rect.width(), 25)
            painter.drawText(label_rect, QtCore.Qt.AlignCenter, self._label_text)
        
        # Draw evaluation text
        painter.setPen(QtGui.QColor(0, 0, 0))
        font = painter.font()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        
        eval_text = f"{self._evaluation:+.2f}"
        text_rect = QtCore.QRect(rect.left(), rect.bottom() - 30, rect.width(), 25)
        painter.drawText(text_rect, QtCore.Qt.AlignCenter, eval_text)
