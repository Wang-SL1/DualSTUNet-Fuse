from .transunet3d import build_transunet3d


def build_unet3d(cfg):
    return build_transunet3d(cfg)
