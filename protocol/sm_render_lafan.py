import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def scene_model(xml_path: Path) -> mujoco.MjModel:
    scene = ET.parse(xml_path).getroot()
    compiler = scene.find('compiler')
    compiler.set('meshdir', (xml_path.parent / compiler.get('meshdir', '')).resolve().as_posix())
    assets = scene.find('asset')
    ET.SubElement(assets, 'texture', name='comparison_grid', type='2d', builtin='checker',
                  rgb1='.90 .92 .94', rgb2='.74 .78 .81', width='128', height='128')
    ET.SubElement(assets, 'material', name='comparison_floor', texture='comparison_grid',
                  texrepeat='2 2', texuniform='true')
    ET.SubElement(assets, 'texture', type='skybox', builtin='gradient', rgb1='.91 .94 .96',
                  rgb2='.68 .77 .83', width='128', height='256')
    world = scene.find('worldbody')
    ET.SubElement(world, 'geom', name='comparison_ground', type='plane', size='0 0 .05',
                  material='comparison_floor', contype='0', conaffinity='0')
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))


def render(trajectory: Path, xml_path: Path, destination: Path) -> None:
    with np.load(trajectory, allow_pickle=False) as archive:
        replay = dict(archive)
    model = scene_model(xml_path)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 145, -17, 2.9
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                 for name in replay['joint_names']]
    if any(i < 0 for i in joint_ids) or len(joint_ids) + 7 != model.nq:
        raise ValueError('The recorded joints do not match the local G1 model')
    addresses = model.jnt_qposadr[joint_ids]
    w, h, title_h = 480, 360, 72
    fps = int(replay['fps'])
    font_dir = Path('C:/Windows/Fonts')
    title = ImageFont.truetype(str(font_dir / 'segoeuib.ttf'), 24)
    caption = ImageFont.truetype(str(font_dir / 'segoeui.ttf'), 16)
    writer = imageio_ffmpeg.write_frames(str(destination), (2*w, h+title_h), fps=fps,
                                         codec='libx264', quality=8, output_params=['-movflags', '+faststart'])
    writer.send(None)
    try:
        with mujoco.Renderer(model, h, w) as renderer:
            for clip_index, name in enumerate(replay['names']):
                score = float(replay['normalized_returns'][clip_index])
                for frame in range(int(replay['lengths'][clip_index])):
                    poses = [replay[key][clip_index, frame] for key in ('reference', 'policy')]
                    root = (poses[0][:3] + poses[1][:3]) * 0.5
                    camera.lookat[:] = [root[0], root[1], 0.70]
                    canvas = Image.new('RGB', (2*w, h+title_h), '#111d28')
                    for panel, pose in enumerate(poses):
                        data.qpos[:7] = pose[:7]
                        data.qpos[addresses] = pose[7:]
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera, options)
                        canvas.paste(Image.fromarray(renderer.render()), (panel*w, title_h))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((16, 8), str(name), font=title, fill='white')
                    draw.text((2*w-16, 13), f'Whole-clip score {score:.3f}   |   {frame/fps:.2f} s',
                              font=caption, fill='#d3e0e8', anchor='ra')
                    draw.text((16, 48), 'REFERENCE MOTION', font=caption, fill='#d3e0e8')
                    draw.text((w+16, 48), 'SUPERMIMIC IN SIMULATION', font=caption, fill='#d3e0e8')
                    draw.line((w, title_h, w, title_h+h), fill='#111d28', width=2)
                    writer.send(np.asarray(canvas).tobytes())
    finally:
        writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('xml', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    render(args.trajectory, args.xml, args.destination)
