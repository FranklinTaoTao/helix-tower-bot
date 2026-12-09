"""Direct X11 memory capture and XTEST input. No screenshot files or subprocesses."""

from Xlib import X, display
from Xlib.ext import xtest
from Xlib.protocol import event

from .capture import NativeCapture
from .vision import HEIGHT, WIDTH


class GameWindow:
    def __init__(self):
        self.display = display.Display()
        self.root = self.display.screen().root
        self.net_name = self.display.intern_atom("_NET_WM_NAME")
        self.net_active = self.display.intern_atom("_NET_ACTIVE_WINDOW")
        for w in self.root.query_tree().children:
            try:
                cls = " ".join(w.get_wm_class() or ())
                prop = w.get_full_property(self.net_name, X.AnyPropertyType)
                name = (
                    prop.value.decode("utf-8", errors="replace")
                    if prop is not None
                    else w.get_wm_name() or ""
                )
                g = w.get_geometry()
                if (
                    "wechatappex" in cls.lower()
                    and (g.width, g.height) == (WIDTH, HEIGHT)
                    and w.get_attributes().map_state == X.IsViewable
                    and "欢乐球球" in name
                ):
                    self.window = w
                    break
            except Exception:
                continue
        else:
            self.display.close()
            raise RuntimeError(f"Open the WeChat 欢乐球球 window at {WIDTH} × {HEIGHT} on X11.")
        self.capture_backend = NativeCapture()
        # XTEST delays block requests on their connection. Keep them off
        # the window-query connection so the next capture can proceed.
        try:
            self.input_display = display.Display(self.display.get_display_name())
        except Exception:
            self.capture_backend.close()
            self.display.close()
            raise
        self.escape_key = self.display.keysym_to_keycode(0xFFC5)  # F8
        self.closed = False

    def focused(self):
        prop = self.root.get_full_property(self.net_active, X.AnyPropertyType)
        return prop is not None and len(prop.value) and int(prop.value[0]) == self.window.id

    def focus(self):
        request = event.ClientMessage(
            window=self.window, client_type=self.net_active, data=(32, [1, X.CurrentTime, 0, 0, 0])
        )
        self.root.send_event(
            request, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask
        )
        self.display.sync()

    def stopped(self):
        keys = self.display.query_keymap()
        pressed = bool(keys[self.escape_key // 8] & (1 << (self.escape_key % 8)))
        pointer = self.root.query_pointer()
        return pressed or (pointer.root_x < 3 and pointer.root_y < 3)

    def capture(self):
        g = self.window.get_geometry()
        if self.window.get_attributes().map_state != X.IsViewable:
            raise RuntimeError("Game window was hidden or minimized.")
        # XGetImage returns the current window pixels directly into Python
        # memory. A synchronous pull has no queued old frames to drain.
        return self.capture_backend.grab(self.window.id, g.width, g.height)

    def click_at(self, x, y):
        if not self.focused() or self.stopped():
            return False
        g = self.window.get_geometry()
        if not (2 <= x < g.width - 2 and 2 <= y < g.height - 2):
            return False
        origin = self.root.translate_coords(self.window, 0, 0)
        target_x, target_y = origin.x + round(x), origin.y + round(y)
        if not (
            0 <= target_x < self.display.screen().width_in_pixels
            and 0 <= target_y < self.display.screen().height_in_pixels
        ):
            return False
        xtest.fake_input(self.input_display, X.MotionNotify, x=target_x, y=target_y)
        xtest.fake_input(self.input_display, X.ButtonPress, 1)
        # Keep the button down for games that poll its state each tick.
        xtest.fake_input(self.input_display, X.ButtonRelease, 1, time=8)
        self.input_display.flush()
        return True

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                # Drain any pending release before closing its connection.
                self.input_display.sync()
            finally:
                self.input_display.close()
                self.capture_backend.close()
                self.display.close()


class HelixWindow(GameWindow):
    """Use the game's existing XGetImage and XTEST connections."""

    def __init__(self):
        super().__init__()
        self.dragging = False
        self.drag_window = self.input_display.create_resource_object("window", self.window.id)
        self.last_pointer_target = None

    def begin_drag(self, x, y):
        if self.dragging or not self.move_pointer(x, y):
            return False
        xtest.fake_input(self.input_display, X.ButtonPress, 1)
        self.input_display.flush()
        self.dragging = True
        return True

    def move_pointer(self, x, y):
        if not self.focused() or self.stopped():
            return False
        geometry = self.window.get_geometry()
        x, y = round(x), round(y)
        if not (4 <= x < geometry.width - 4 and 50 <= y < geometry.height - 4):
            return False
        origin = self.root.translate_coords(self.window, 0, 0)
        target_x, target_y = origin.x + x, origin.y + y
        screen = self.display.screen()
        if not (0 <= target_x < screen.width_in_pixels and 0 <= target_y < screen.height_in_pixels):
            return False
        xtest.fake_input(self.input_display, X.MotionNotify, x=target_x, y=target_y)
        self.input_display.flush()
        self.last_pointer_target = (x, y)
        return True

    def pointer_displaced(self):
        if not self.dragging or self.last_pointer_target is None:
            return False
        # Query on the input connection so it follows the last XTEST event.
        observed = self.drag_window.query_pointer()
        x, y = self.last_pointer_target
        return (
            not observed.same_screen or abs(observed.win_x - x) > 2 or abs(observed.win_y - y) > 2
        )

    def end_drag(self):
        if self.dragging:
            xtest.fake_input(self.input_display, X.ButtonRelease, 1)
            self.input_display.flush()
            self.dragging = False

    def close(self):
        self.end_drag()
        super().close()
