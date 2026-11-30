import argparse
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def scene_model(xml_path: Path, overlay: bool = False) -> mujoco.MjModel:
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
    if overlay:
        visual = scene.find('visual')
        if visual is None:
            visual = ET.SubElement(scene, 'visual')
        framebuffer = visual.find('global')
        if framebuffer is None:
            framebuffer = ET.SubElement(visual, 'global')
        framebuffer.set('offwidth', '960')
        framebuffer.set('offheight', '536')
        reference = world.find("body[@name='pelvis']")
        if reference is None:
            raise ValueError('The G1 scene has no pelvis body')
        actual = deepcopy(reference)
        ET.SubElement(assets, 'material', name='ground_truth_motion', rgba='.93 .71 .38 1')
        ET.SubElement(assets, 'material', name='actual_motion', rgba='.10 .62 1 .44')
        for body, material in ((reference, 'ground_truth_motion'), (actual, 'actual_motion')):
            for geom in body.iter('geom'):
                if 'mesh' in geom.attrib:
                    geom.set('material', material)
        for element in actual.iter():
            if 'name' in element.attrib:
                element.set('name', 'actual_' + element.get('name'))
        world.append(actual)
    ET.SubElement(world, 'geom', name='comparison_ground', type='plane', size='0 0 .05',
                  material='comparison_floor', contype='0', conaffinity='0')
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))


def pose_addresses(model: mujoco.MjModel, names: np.ndarray, prefix: str = '') -> tuple[slice, np.ndarray]:
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + 'pelvis')
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name) for name in names]
    if root_id < 0 or any(joint_id < 0 for joint_id in joint_ids):
        raise ValueError('The recorded joints do not match the local G1 model')
    root_joint = model.body_jntadr[root_id]
    if root_joint < 0 or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('The G1 pelvis must have a free joint')
    start = model.jnt_qposadr[root_joint]
    return slice(start, start + 7), model.jnt_qposadr[joint_ids]


def set_pose(data: mujoco.MjData, addresses: tuple[slice, np.ndarray], pose: np.ndarray) -> None:
    root, joints = addresses
    data.qpos[root] = pose[:7]
    data.qpos[joints] = pose[7:]


def render(trajectory: Path, xml_path: Path, destination: Path, overlay: bool = False) -> None:
    with np.load(trajectory, allow_pickle=False) as archive:
        replay = dict(archive)
    model = scene_model(xml_path, overlay)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 145, -17, 2.9
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    addresses = pose_addresses(model, replay['joint_names'])
    actual_addresses = pose_addresses(model, replay['joint_names'], 'actual_') if overlay else None
    w, h, title_h = (960, 536, 72) if overlay else (480, 360, 72)
    total_width = w if overlay else 2*w
    fps = int(replay['fps'])
    font_dir = Path('C:/Windows/Fonts')
    title = ImageFont.truetype(str(font_dir / 'segoeuib.ttf'), 24)
    caption = ImageFont.truetype(str(font_dir / 'segoeui.ttf'), 16)
    writer = imageio_ffmpeg.write_frames(str(destination), (total_width, h+title_h), fps=fps,
                                         codec='libx264', quality=8, output_params=['-movflags', '+faststart'])
    writer.send(None)
    try:
        with mujoco.Renderer(model, h, w) as renderer:
            for clip_index, name in enumerate(replay['names']):
                score = float(replay['normalized_returns'][clip_index])
                length = int(replay['lengths'][clip_index])
                for frame in range(length):
                    poses = [replay[key][clip_index, frame] for key in ('reference', 'policy')]
                    root = (poses[0][:3] + poses[1][:3]) * 0.5
                    camera.lookat[:] = [root[0], root[1], 0.70]
                    canvas = Image.new('RGB', (total_width, h+title_h), '#111d28')
                    if actual_addresses is not None:
                        set_pose(data, addresses, poses[0])
                        set_pose(data, actual_addresses, poses[1])
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera, options)
                        canvas.paste(Image.fromarray(renderer.render()), (0, title_h))
                    else:
                        for panel, pose in enumerate(poses):
                            set_pose(data, addresses, pose)
                            mujoco.mj_forward(model, data)
                            renderer.update_scene(data, camera, options)
                            canvas.paste(Image.fromarray(renderer.render()), (panel*w, title_h))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((16, 8), str(name), font=title, fill='white')
                    draw.text((total_width-16, 13), f'Whole-clip score {score:.3f}   |   {frame/fps:.2f} s',
                              font=caption, fill='#d3e0e8', anchor='ra')
                    if overlay:
                        draw.text((16, 44), 'GROUND TRUTH', font=caption, fill='#eec268')
                        draw.text((175, 44), 'ACTUAL SIMULATION  /  TRANSLUCENT', font=caption, fill='#65bcff')
                    else:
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
    parser.add_argument('--overlay', action='store_true', help='Overlay a translucent policy rollout on solid ground truth')
    args = parser.parse_args()
    render(args.trajectory, args.xml, args.destination, args.overlay)
