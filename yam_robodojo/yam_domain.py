"""Reproducible, opt-in episode domains for the native YAM suite."""
from pathlib import Path
import random

import numpy as np

SPLITS = ("train", "validation", "test")
PALETTE = {
    "train": ("#bc3535", "#3164c3", "#378047", "#e4dac8"),
    "validation": ("#e9c53b", "#2b9897"),
    "test": ("#874ac8", "#ec762d"),
}
MODES = ("baseline", "exposure", "mug", "combined")


def split(layout):
    if layout < 0:
        raise ValueError("Negative layout")
    return "validation" if layout < 10 else "test" if layout < 20 else "train"


def select(env, partition):
    if partition not in SPLITS:
        raise ValueError(partition)
    for i in env.layouts:
        file = Path(env.sim.seed_manager.seed_info[i]["scene_layout"])
        if file.name != f"{env.task.name}_{i}.json":
            raise ValueError(f"Noncontiguous layout files at {file}. Install all preceding IDs.")
    return [i for i in env.layouts if split(i) == partition]


def plan(task, layout, partition, mode, seed, prompt):
    if partition != split(layout) or mode not in MODES or seed < 0:
        raise ValueError("Invalid split, domain mode or seed")
    mugs = task == "hang_mugs"
    if mode == "mug" and not mugs:
        raise ValueError("Mug variation requires hang_mugs")
    rng = random.Random(f"yam-v1/{task}/{layout}/{seed}")
    lo, hi = {"train": (0.02, 0.09), "validation": (0.10, 0.13), "test": (0.14, 0.18)}[partition]
    gain = 1 + rng.choice((-1, 1)) * rng.uniform(lo, hi)
    colors = {}
    if mugs and mode in ("mug", "combined"):
        if prompt.strip() != "Hang all the mugs on the mug rack.":
            raise ValueError("Only the audited color-independent native mug prompt permits recoloring")
        colors = {f"mug{i}": rng.choice(PALETTE[partition]) for i in range(3)}
    return dict(version=1, split=partition, seed=seed, mode=mode, layout=layout, task=task,
                exposure=gain if mode in ("exposure", "combined") else 1., colors=colors)


def exploration_plan(task,layout,seed,prompt):
    # Color changes only for the already audited color-independent mug instruction.
    d=plan(task,layout,'train','combined' if task=='hang_mugs' else 'exposure',seed,prompt)
    rng=random.Random(f'contrast/{task}/{layout}/{seed}')
    d.update(contrast=rng.uniform(.92,1.08),gamma_rgb=rng.uniform(.92,1.08),version=2)
    return d


def expose(obs, domain):
    gain = domain["exposure"]
    if gain != 1.:
        lut = np.rint(np.clip(np.arange(256) * gain, 0, 255)).astype(np.uint8)
        obs["images"] = {name: lut[image] for name, image in obs["images"].items()}
    if 'contrast' in domain:
        values=np.arange(256,dtype=np.float32)/255
        curve=(values**domain['gamma_rgb']-.5)*domain['contrast']+.5
        lut=np.rint(255*np.clip(curve,0,1)).astype(np.uint8)
        obs['images']={k:lut[v] for k,v in obs['images'].items()}
    return obs


def paint(sim, colors, slot=0):
    """Override only rigid mug prim bindings in a removable USD session sublayer."""
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdShade

    records = sim.reward_manager.func_parser.layout_manager.object_records_by_type["Rigid"]
    paths = {r["label"]: r["prim_path"] for r in records.layout_records_by_env[slot]
             if r.get("label") in colors and r["category"] == "mug"}
    if set(paths) != set(colors):
        raise RuntimeError("Missing rigid mug prim paths")
    stage = omni.usd.get_context().get_stage()
    session = stage.GetSessionLayer()
    layer = Sdf.Layer.CreateAnonymous("yam_colors.usda")
    session.subLayerPaths.insert(0, layer.identifier)

    def undo():
        if layer.identifier in session.subLayerPaths:
            session.subLayerPaths.remove(layer.identifier)

    try:
        with Usd.EditContext(stage, layer):
            for label, color in colors.items():
                root = stage.GetPrimAtPath(paths[label])
                if not root.IsValid():
                    raise RuntimeError(paths[label])
                path = f"/YamDomain/slot{slot}/" + label
                mat = UsdShade.Material.Define(stage, path)
                shader = UsdShade.Shader.Define(stage, path + "/Surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                rgb = [float(int(color[i:i+2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                binding = UsdShade.MaterialBindingAPI.Apply(root)
                binding.Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                if binding.ComputeBoundMaterial()[0].GetPath() != mat.GetPath():
                    raise RuntimeError("Material binding not applied")
    except BaseException:
        undo()
        raise
    return undo

