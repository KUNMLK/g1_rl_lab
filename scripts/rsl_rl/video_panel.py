"""Record env 0 sensors next to the full third-person viewport."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


TITLE, BODY = _font(18), _font(15)
NEAREST = getattr(Image, "Resampling", Image).NEAREST


def colors(values, limit, palette):
    ramp = np.asarray(palette)
    u = np.clip(np.nan_to_num(values, nan=0.) / limit, 0, 1)
    rgb = np.stack([np.interp(u, np.linspace(0, 1, len(ramp)), c)
                    for c in ramp.T], axis=-1).astype(np.uint8)
    rgb[~np.isfinite(values)] = (45, 48, 56)
    return Image.fromarray(rgb)


def compose(frame, heights=None, depth=None, cmd=0., actual=0.):
    panel = Image.new("RGB", (400, 720), "#101c2a")
    draw = ImageDraw.Draw(panel)
    def label(y, text, title=False):
        draw.text((20, y), text, font=TITLE if title else BODY,
                  fill="#ffffff" if title else "#b5cbdc")
    label(12, f"VX    target {cmd:+.2f}    actual {actual:+.2f} m/s")
    if depth is not None:
        top = 48 if heights is not None else 202
        label(top, "DEPTH    /    64 x 38", True)
        palette = [(255,228,113),(40,185,184),(36,49,109)]
        view = colors(depth.reshape(38, 64), 3., palette)
        panel.paste(view.resize((320,190), NEAREST), (40,top+30))
        label(top+226, "Near  0 m   /   yellow         Far  3 m   /   blue")
    if heights is not None:
        top = 310 if depth is not None else 76
        label(top, "TERRAIN    /    17 x 11    /    10 cm", True)
        # Isaac Lab xy order is [Y, X]. Top is +X, screen left is +Y.
        grid = heights.reshape(11,17).T[::-1,::-1]
        palette = [(34,102,197),(229,236,238),(222,91,34)]
        scale = 19 if depth is not None else 27
        w, h = 11*scale, 17*scale
        x, y = (400-w)//2, top+51
        label(top+26, "Forward  +X     /     left  +Y")
        panel.paste(colors(grid+0.3, .6, palette).resize((w,h),NEAREST), (x,y))
        cx, cy = 200, y+h//2
        draw.ellipse((cx-5,cy-5,cx+5,cy+5),outline="#0f172a",width=2)
        label(y+h+6, "Blue  -0.30 m     |     Orange  +0.30 m")
    rgb = np.asarray(frame)[:, :, :3]
    if rgb.shape[0] != 720:
        panel = panel.resize((400, rgb.shape[0]))
    return np.concatenate((rgb, np.asarray(panel)), axis=1)


def sensor_frame(frame, env, show_height, show_depth):
    scene = env.scene
    robot = scene["robot"].data
    heights = depth = None
    if show_height:
        z = scene["height_scanner"].data.ray_hits_w[0, :, 2]
        # Reverse the Teacher sign for display: positive means raised terrain.
        heights = (z - robot.root_pos_w[0, 2] + 0.78).detach().cpu().numpy()
    if show_depth:
        depth = scene["depth_camera"].data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    cmd = env.command_manager.get_command("base_velocity")[0, 0].item()
    return compose(frame, heights, depth, cmd, robot.root_lin_vel_b[0, 0].item())
