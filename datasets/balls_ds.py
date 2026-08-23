"""
https://github.com/zhixuan-lin/G-SWM
"""

from torch.utils.data import Dataset, DataLoader
import h5py
import os
import numpy as np
import torch


class Balls(Dataset):
    def __init__(
        self,
        root,
        mode,
        ep_len=None,
        sample_length=20,
        train_window_mode="sliding",
        train_window_stride=1,
        train_max_frames=None,
        return_physics_metadata=False,
    ):
        """
        Args:
            root: dataset root
            mode: one of ['train', 'val', 'test']
            ep_len: episode length of the dataset file
            sample_length: the actual maximum episode length you want
        """
        assert mode in ['train', 'val', 'valid', 'test']
        if mode == 'valid':
            mode = 'val'
        self.root = root
        file = os.path.join(self.root, f'{mode}.hdf5')
        assert os.path.exists(file), 'Path {} does not exist'.format(file)
        self.file = file

        self.mode = mode
        self.sample_length = int(sample_length)
        self.train_window_mode = str(train_window_mode).strip().lower()
        if self.train_window_mode not in {
            "sliding",
            "random",
            "strided",
            "non_overlapping",
        }:
            raise ValueError(
                f"Unknown train_window_mode: {train_window_mode}"
            )
        self.train_window_stride = int(train_window_stride)
        self.return_physics_metadata = bool(return_physics_metadata)
        if self.train_window_stride <= 0:
            raise ValueError(
                "train_window_stride must be a positive integer, "
                f"got {train_window_stride}"
            )
        with h5py.File(self.file, "r") as f:
            detected_ep_len = int(f["imgs"].shape[1])
            if self.return_physics_metadata:
                required = {
                    "object_collision_by_transition",
                    "wall_bounce_by_transition",
                }
                missing = sorted(required.difference(f.keys()))
                if missing:
                    raise ValueError(
                        "Physics metadata was requested, but the HDF5 file "
                        f"is missing {missing}: {self.file}"
                    )
        self.ep_len = detected_ep_len if ep_len is None else int(ep_len)
        if self.ep_len != detected_ep_len:
            raise ValueError(
                f"Configured ep_len={self.ep_len} does not match "
                f"HDF5 length={detected_ep_len}"
            )
        self.train_frames = (
            self.ep_len
            if train_max_frames is None
            else min(self.ep_len, int(train_max_frames))
        )
        if self.sample_length > self.train_frames and self.mode == "train":
            raise ValueError(
                f"sample_length={self.sample_length} exceeds available "
                f"training frames={self.train_frames}"
            )
        if self.train_window_mode == "non_overlapping":
            self.seq_per_episode = max(
                1, self.train_frames // self.sample_length
            )
        elif self.train_window_mode == "strided":
            max_start = self.train_frames - self.sample_length
            self.seq_per_episode = max(
                1, (max_start // self.train_window_stride) + 1
            )
        else:
            self.seq_per_episode = (
                self.train_frames - self.sample_length + 1
            )

    def __getitem__(self, index):

        with h5py.File(self.file, 'r') as f:
            self.imgs = f['imgs']
            self.positions = f['positions']
            self.sizes = f['sizes']
            self.ids = f['ids']
            self.in_camera = f['in_camera']

            if self.mode == 'train':
                # Implement continuous indexing
                ep = index // self.seq_per_episode
                window_index = index % self.seq_per_episode
                if self.train_window_mode == "random":
                    offset = int(
                        np.random.randint(
                            0,
                            self.train_frames - self.sample_length + 1,
                        )
                    )
                elif self.train_window_mode == "non_overlapping":
                    offset = window_index * self.sample_length
                elif self.train_window_mode == "strided":
                    offset = window_index * self.train_window_stride
                else:
                    offset = window_index
                end = offset + self.sample_length
                img = self.imgs[ep][offset:end]
                pos = self.positions[ep][offset:end]
                size = self.sizes[ep][offset:end]
                id = self.ids[ep][offset:end]
                in_camera = self.in_camera[ep][offset:end]
            else:
                ep = index
                offset = 0
                img = self.imgs[index]
                pos = self.positions[index]
                size = self.sizes[index]
                id = self.ids[index]
                in_camera = self.in_camera[index]
                img = img[: self.sample_length]
                pos = pos[: self.sample_length]
                size = size[: self.sample_length]
                id = id[: self.sample_length]
                in_camera = in_camera[: self.sample_length]

            physics_metadata = None
            if self.return_physics_metadata:
                transition_slice = slice(offset, offset + self.sample_length - 1)
                physics_metadata = {
                    "episode_index": np.int64(ep),
                    "window_offset": np.int64(offset),
                    "object_collision_by_transition": np.asarray(
                        f["object_collision_by_transition"][
                            ep, transition_slice
                        ],
                        dtype=np.bool_,
                    ),
                    "wall_bounce_by_transition": np.asarray(
                        f["wall_bounce_by_transition"][ep, transition_slice],
                        dtype=np.bool_,
                    ),
                }

        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        img = img.float() / 255.0

        result = (img, pos, size, id, in_camera)
        if physics_metadata is not None:
            return (*result, physics_metadata)
        return result

    def __len__(self):
        with h5py.File(self.file, 'r') as f:
            length = len(f['imgs'])
            if self.mode == 'train':
                return length * self.seq_per_episode
            else:
                return length


class BallsImage(Dataset):
    def __init__(self, root, mode, ep_len=None, sample_length=20):
        """
        Args:
            root: dataset root
            mode: one of ['train', 'val', 'test']
            ep_len: episode length of the dataset file
            sample_length: the actual maximum episode length you want
        """
        assert mode in ['train', 'val', 'valid', 'test']
        if mode == 'valid':
            mode = 'val'
        self.root = root
        file = os.path.join(self.root, f'{mode}.hdf5')
        assert os.path.exists(file), 'Path {} does not exist'.format(file)
        self.file = file

        self.mode = mode
        self.sample_length = sample_length

        with h5py.File(self.file, "r") as f:
            detected_ep_len = int(f["imgs"].shape[1])
        self.ep_len = detected_ep_len if ep_len is None else int(ep_len)
        if self.ep_len != detected_ep_len:
            raise ValueError(
                f"Configured ep_len={self.ep_len} does not match "
                f"HDF5 length={detected_ep_len}"
            )
        self.seq_per_episode = self.ep_len - self.sample_length + 1

    def __getitem__(self, index):

        with h5py.File(self.file, 'r') as f:
            self.imgs = f['imgs']
            self.positions = f['positions']
            self.sizes = f['sizes']
            self.ids = f['ids']
            self.in_camera = f['in_camera']

            # Implement continuous indexing
            ep = index // self.seq_per_episode
            offset = index % self.seq_per_episode
            end = offset + self.sample_length
            img = self.imgs[ep][offset:end]
            pos = self.positions[ep][offset:end]
            size = self.sizes[ep][offset:end]
            id = self.ids[ep][offset:end]
            in_camera = self.in_camera[ep][offset:end]

        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        img = img.float() / 255.0

        return img, pos, size, id, in_camera

    def __len__(self):
        with h5py.File(self.file, 'r') as f:
            length = len(f['imgs'])
            return length * self.seq_per_episode


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    root = '/media/newhd/data/gswm_balls/BALLS_INTERACTION'
    mode = 'train'
    ds = Balls(root, mode, ep_len=100, sample_length=10)
    dl = DataLoader(ds, shuffle=True, batch_size=2)

    batch = next(iter(dl))
    img, _, _, _, _ = batch
    print(f'image shape: {img.shape}')
    fig = plt.figure(dpi=300)
    for i in range(len(img[0])):
        im = img[0][i].permute(1, 2, 0).data.cpu().numpy()
        ax = fig.add_subplot(1, len(img[0]), i + 1)
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(f'{i}')
    plt.show()
