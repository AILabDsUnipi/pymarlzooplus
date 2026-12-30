from __future__ import annotations

import inspect
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator, Mapping, NamedTuple, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from pymarlzooplus.utils.runtime.config_utils import (
    validate_image_encoder_options,
    validate_trainable_cnn_options,
)
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from albumentations import PadIfNeeded
    from numpy import ndarray
    from torch import Tensor


class ImageEncoder(nn.Module):
    """Observation wrapper for converting images to vectors (using a pretrained image encoder) or
    for preparing images to be fed to a CNN.

    Args:
        called_from (str): Identifier selecting the environment, algorithm, component, or
            named resource used by this operation.
        centralized_image_encoding (bool): Whether to use the configured trainable,
            centralized, or CUDA image-encoding path.
        trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
            image-encoding path.
        image_encoder (str): Image-encoder backend selected by the environment wrapper.
        image_encoder_batch_size (int): Maximum number of images processed in one encoder
            minibatch.
        image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
            or CUDA image-encoding path.
    """

    def __init__(
        self,
        called_from: str,  # Valid options: "env", "parallel_runner"
        centralized_image_encoding: bool,
        trainable_cnn: bool,
        image_encoder: str,
        image_encoder_batch_size: int,
        image_encoder_use_cuda: bool,
    ) -> None:
        """Configure frozen image representations or preprocessing for a trainable CNN.

        called_from distinguishes environment workers from the parent parallel runner. With
        centralized encoding, workers pass raw observations and the parent owns the frozen
        encoder. The selected encoder determines preprocessing, batching, device, and
        feature-space metadata.

        Args:
            called_from (str): Identifier selecting the environment, algorithm, component, or
                named resource used by this operation.
            centralized_image_encoding (bool): Whether to use the configured trainable,
                centralized, or CUDA image-encoding path.
            trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
                image-encoding path.
            image_encoder (str): Image-encoder backend selected by the environment wrapper.
            image_encoder_batch_size (int): Maximum number of images processed in one encoder
                minibatch.
            image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
                or CUDA image-encoding path.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: The mode, device flag or frozen encoder batch limit is invalid.
        """

        super(ImageEncoder, self).__init__()

        # Direct environment callers may bypass the launcher. Validate before
        # importing a backend, downloading weights or allocating device memory.
        validate_image_encoder_options(
            {
                "centralized_image_encoding": centralized_image_encoding,
                "trainable_cnn": trainable_cnn,
                "image_encoder_batch_size": image_encoder_batch_size,
                "image_encoder_use_cuda": image_encoder_use_cuda,
            },
        )
        if centralized_image_encoding and trainable_cnn:
            raise ValueError("centralized_image_encoding requires trainable_cnn=False")

        self.called_from = called_from
        self.centralized_image_encoding = centralized_image_encoding
        self.trainable_cnn = trainable_cnn
        self.print_info = None

        ## Define image encoder. In this case, a pretrained model is used frozen, i.e., without further training.
        self.image_encoder = None
        self.observation_space = None
        if self.centralized_image_encoding is False or (
            self.centralized_image_encoding is True and self.called_from == "parallel_runner"
        ):
            if self.trainable_cnn is False:
                # Define the device to be used
                self.device = "cpu"
                if image_encoder_use_cuda is True and torch.cuda.is_available() is True:
                    self.device = "cuda"

                # Define the batch size of the image encoder
                self.image_encoder_batch_size = image_encoder_batch_size

                # Encoder
                self.image_encoder_predict = None
                if image_encoder == "ResNet18":
                    # Imports
                    import albumentations as A
                    from albumentations.pytorch import ToTensorV2
                    from torch import nn
                    from torchvision.models import resnet18

                    # Define ResNet18
                    self.print_info = "Loading pretrained ResNet18 model..."
                    self.image_encoder = resnet18(weights="IMAGENET1K_V1")
                    self.image_encoder.fc = nn.Identity()
                    self.image_encoder = to_cuda(self.image_encoder, self.device)
                    self.image_encoder.eval()

                    # Image transformations
                    img_size = 224
                    self.transform = A.Compose(
                        [
                            A.LongestMaxSize(
                                max_size=img_size, interpolation=1
                            ),  # Resize the longest side to 224
                            self.make_pad_if_needed(
                                img_size=img_size, border_mode=0, value=(0, 0, 0)
                            ),  # Pad to make the image square
                            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                            ToTensorV2(),
                        ]
                    )

                    # Get the number of features by feeding the model with a dummy input
                    dummy_input = np.ones((1, img_size, img_size, 3), dtype=np.uint8) * 255
                    dummy_output = self.resnet18_predict(dummy_input)
                    n_features = dummy_output.shape[1]

                    # Define the function to get predictions
                    self.image_encoder_predict = self.resnet18_predict

                elif image_encoder == "SlimSAM":
                    # Imports
                    from transformers import SamModel, SamProcessor

                    # Define SAM
                    self.print_info = "Loading pretrained SlimSAM model..."
                    self.image_encoder = to_cuda(
                        SamModel.from_pretrained("Zigeng/SlimSAM-uniform-50"), self.device
                    )
                    self.image_encoder.eval()

                    # Image transformations
                    self.processor = SamProcessor.from_pretrained("Zigeng/SlimSAM-uniform-50")

                    # Get the number of features by feeding the model with a dummy input
                    img_size = 224
                    dummy_input = np.ones((1, img_size, img_size, 3), dtype=np.uint8) * 255
                    dummy_output = self.sam_predict(dummy_input)
                    n_features = dummy_output.shape[1]

                    # Define the function to get predictions
                    self.image_encoder_predict = self.sam_predict

                elif image_encoder == "CLIP":
                    # Imports
                    from transformers import AutoProcessor, CLIPVisionModel

                    # Define CLIP-image-encoder
                    self.print_info = "Loading pretrained CLIP-image-encoder model..."
                    self.image_encoder = to_cuda(
                        CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32"), self.device
                    )
                    self.image_encoder.eval()

                    # Image transformations
                    self.processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")

                    # Get the number of features by feeding the model with a dummy input
                    img_size = 224
                    dummy_input = np.ones((1, img_size, img_size, 3), dtype=np.uint8) * 255
                    dummy_output = self.clip_predict(dummy_input)
                    n_features = dummy_output.shape[1]

                    # Define the function to get predictions
                    self.image_encoder_predict = self.clip_predict

                else:
                    raise NotImplementedError(f"Invalid image encoder: {image_encoder}")

                # Define the observation space
                self.observation_space = (n_features,)

            elif self.trainable_cnn is True:
                # In this case, we use NatureCNN, adopted from openAI:
                # https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/torch_layers.py

                # Image transformations.
                # Images will be downscaled to 224 max-size, reducing the complexity,
                # and will be padded (if needed) to become square.
                # Keep RGB bytes for replay and transfer. TrainableImageEncoder divides
                # each microbatch by 255 on the CNN device just before convolution.
                import albumentations as A
                from albumentations.pytorch import ToTensorV2

                img_size = 224
                self.transform = A.Compose(
                    [
                        A.LongestMaxSize(
                            max_size=img_size, interpolation=1
                        ),  # Resize the longest side to 224
                        self.make_pad_if_needed(
                            img_size=img_size, border_mode=0, value=(0, 0, 0)
                        ),  # Pad to make the image square
                        ToTensorV2(),
                    ]
                )

                # Define the observation space
                self.observation_space = (3, img_size, img_size)
            else:
                raise NotImplementedError()

    @staticmethod
    def make_pad_if_needed(
        img_size: int, border_mode: int, value: Tuple[int, int, int]
    ) -> PadIfNeeded:
        """Build square-image padding using the installed Albumentations parameter name for the
        fill color.

        Args:
            img_size (int): Target height and width after padding to a square.
            border_mode (int): OpenCV border mode controlling how image padding pixels are
                generated.
            value (Tuple[int, int, int]): RGB fill color used for constant border padding.

        Returns:
            PadIfNeeded: Configured Albumentations padding transform using the installed
                constructor parameter names.
        """

        import albumentations as A

        params = inspect.signature(A.PadIfNeeded).parameters
        kwargs = dict(
            min_height=img_size,
            min_width=img_size,
            border_mode=border_mode,
        )
        if "fill" in params:  # Albumentations >= 2.0
            kwargs["fill"] = value
        else:  # Albumentations < 2.0
            kwargs["value"] = value

        return A.PadIfNeeded(**kwargs)

    def resnet18_predict(self, observation: Union[ndarray, Sequence[ndarray]]) -> ndarray:
        """observation: np.array of shape [batch_size, height, width, 3]

        Args:
            observation (Union[ndarray, Sequence[ndarray]]): Input image or image batch;
                preprocessing converts the environment channel ordering into the encoder input
                ordering.

        Returns:
            ndarray: observation: np.array of shape [batch_size, height, width, 3]
        """

        assert isinstance(observation, np.ndarray), (
            f"'observation' is not a numpy array! 'type(observation)': {type(observation)} "
        )
        assert observation.ndim == 4 and observation.shape[3] == 3, (
            f"'observation' has not the right dimensions! 'observation.shape': {observation.shape}"
        )

        observation = [self.transform(image=obs)["image"][None] for obs in observation]
        observation = torch.concatenate(observation, dim=0)
        observation = to_cuda(observation, self.device)
        with torch.no_grad():
            observation = self.image_encoder(observation)
            observation = observation.detach().cpu().numpy()

        return observation

    def sam_predict(self, observation: ndarray) -> ndarray:
        """Encode RGB images into one flattened, frozen SlimSAM feature vector each.

        Args:
            observation (ndarray): RGB image batch shaped ``[B, H, W, 3]``, normally
                uint8 environment pixels. The configured processor prepares the model's
                channel-first input without modifying the caller's images.

        Returns:
            ndarray: CPU features shaped ``[B, C * H_e * W_e]``, where ``C, H_e, W_e``
                are the embedding channel and spatial dimensions. Batch order and logical
                channel/row/column order are preserved, regardless of tensor strides.
                Values retain the model's output dtype (float32 for the configured model).
                Inference records no gradients; flattening may copy incompatible layouts.

        Raises:
            AssertionError: The input is not a four-dimensional NumPy RGB batch.
        """

        assert isinstance(observation, np.ndarray), (
            f"'observation' is not a numpy array! 'type(observation)': {type(observation)} "
        )
        assert observation.ndim == 4 and observation.shape[3] == 3, (
            f"'observation' has not the right dimensions! 'observation.shape': {observation.shape}"
        )

        observation = to_cuda(
            self.processor(observation, return_tensors="pt")["pixel_values"], self.device
        )
        with torch.no_grad():
            observation = self.image_encoder.get_image_embeddings(pixel_values=observation)
            bs = observation.shape[0]
            # [B, C, H_e, W_e] -> [B, C*H_e*W_e]. Some SlimSAM implementations
            # return strided embeddings; reshape preserves feature order and copies
            # only when their layout cannot be flattened as a view.
            observation = observation.reshape(bs, -1).detach().cpu().numpy()

        return observation

    def clip_predict(
        self, observation: Union[ndarray, Sequence[ndarray]]
    ) -> Union[ndarray, Sequence[ndarray]]:
        """observation: np.array of shape [batch_size, height, width, 3]

        Args:
            observation (Union[ndarray, Sequence[ndarray]]): Input image or image batch;
                preprocessing converts the environment channel ordering into the encoder input
                ordering.

        Returns:
            Union[ndarray, Sequence[ndarray]]: observation: np.array of shape [batch_size,
                height, width, 3]
        """

        assert isinstance(observation, np.ndarray), (
            f"'observation' is not a numpy array! 'type(observation)': {type(observation)} "
        )
        assert observation.ndim == 4 and observation.shape[3] == 3, (
            f"'observation' has not the right dimensions! 'observation.shape': {observation.shape}"
        )

        observation = to_cuda(self.processor(images=observation, return_tensors="pt"), self.device)
        with torch.no_grad():
            observation = self.image_encoder(**observation).pooler_output
            observation = observation.detach().cpu().numpy()

        return observation

    def observation(
        self,
        observations: Union[Mapping[str, ndarray], Tuple[Mapping[str, ndarray], object]],
    ) -> Tuple[Union[ndarray, Mapping[str, ndarray]], ...]:
        """Convert agent-keyed image observations to the configured representation.

        Frozen encoders process images in bounded batches. Trainable CNN mode
        returns preprocessed images. Workers that defer encoding return raw
        observations for the shared encoder.

        Args:
            observations: Agent images in environment order, optionally paired
                with the reset information dictionary.

        Returns:
            Features or images in input order. For deferred encoding the only
            element is the original mapping, preserving missing agent identities.
        """

        if isinstance(observations, tuple):
            # When 'observations' is tuple it means that it has been called from gym reset()
            # and it carries pettingzoo observations and info
            observations = observations[0]

        observations_ = []
        if self.trainable_cnn is False and (
            self.centralized_image_encoding is False
            or (self.centralized_image_encoding is True and self.called_from == "parallel_runner")
        ):
            # Keep references in agent order. Stack only the current slice so
            # CPU preprocessing and GPU inference share the same upper bound,
            # including the final partial batch. An equality-based flush can
            # silently accumulate every image with an invalid limit.
            images = tuple(observations.values())
            limit = self.image_encoder_batch_size
            for start in range(0, len(images), limit):
                group = images[start : start + limit]
                observations_.extend(self.image_encoder_predict(np.stack(group)))

        elif self.trainable_cnn is True and self.centralized_image_encoding is False:
            # Preprocess images for a CNN network.
            observations_ = [
                self.transform(image=observation_)["image"].detach().cpu().numpy()
                for observation_ in observations.values()
            ]

        elif (
            self.trainable_cnn is False
            and self.centralized_image_encoding is True
            and self.called_from == "env"
        ):
            observations_ = [observations]

        else:
            raise NotImplementedError()

        return tuple(
            observations_,
        )


def restore_image_border(images: Tensor, size: Tuple[int, int]) -> Tensor:
    """Recreate the same centered constant border as the observation transform.

    Args:
        images: Tensor with any leading axes followed by height and width.
        size: Full model input height and width, including any removed padding.

    Returns:
        Original tensor for a full image, otherwise a padded tensor on the same device.
        Odd spare pixels belong on the bottom and right.
    """
    dh = size[0] - images.shape[-2]
    dw = size[1] - images.shape[-1]
    if dh < 0 or dw < 0:
        raise ValueError("Stored image exceeds the configured model input shape")
    if dh or dw:
        return nn.functional.pad(images, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
    return images


class IndexedFrames(NamedTuple):
    """A selection of rollout frames that can be split before gathering pixels.

    Attributes:
        pixels: Original (episode, time, agent, C, H, W) tensor, possibly a
            strided view. Keep it unchanged until the corresponding backward pass.
        indices: Long tensor on the same device, with trailing (episode, time,
            agent) coordinates. Leading axes specify the output feature layout.
            A time of -1 represents a zero-padded recurrent position.
    """

    pixels: Tensor
    indices: Tensor


def select_frame_steps(
    frames: Union[Tensor, IndexedFrames],
    steps: Union[int, slice],
) -> Union[Tensor, IndexedFrames]:
    """Select time positions from a dense rollout or an indexed PPO minibatch.

    Args:
        frames: Images or frame coordinates with leading batch, time and agent axes.
        steps: An integer for one policy step or a slice retaining the critic time axis.

    Returns:
        A view of the selected images or coordinates. For PPO, time zero is the
        minibatch's single decision, whose replay time is already in its coordinates.
    """
    if isinstance(frames, IndexedFrames):
        return IndexedFrames(frames.pixels, frames.indices[:, steps])
    return frames[:, steps]


class TrainableImageEncoder(nn.Module):
    """NatureCNN network, or in other words,
    CNN from DQN Nature paper:
        Mnih, Volodymyr, et al.
        "Human-level control through deep reinforcement learning."
        Nature 518.7540 (2015): 529-533.
    Code adopted from:
    https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/torch_layers.py

    Args:
        input_shape (Union[int, Tuple[int, ...], Tuple[Tuple[int, ...], int]]): Input
            feature width, or image dimensions together with the width of appended non-image
            features.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(
        self,
        input_shape: Union[int, Tuple[int, ...], Tuple[Tuple[int, ...], int]],
        args: SimpleNamespace,
    ) -> None:
        """Construct a Nature-style CNN and projection to cnn_features_dim.

        Validate the projection before allocating convolution weights or running
        a dummy frame to determine the flattened width. The CNN may run on a
        separate configured device from the rest of the learner.

        Args:
            input_shape (Union[int, Tuple[int, ...], Tuple[Tuple[int, ...], int]]): Input
                feature width, or image dimensions together with the width of appended non-image
                features.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: The feature count or microbatch limit is invalid.
            AssertionError: The input has neither one nor three channels.
        """
        super(TrainableImageEncoder, self).__init__()
        self.args = args

        self.features_dim: int = args.cnn_features_dim
        self.microbatch: int = vars(args).get("cnn_microbatch_size", 0)
        validate_trainable_cnn_options(self.features_dim, self.microbatch)
        self.image_size = tuple(input_shape[0][-2:])

        # CNN computation may use a different device from the policy. forward moves
        # features back to the learner device while retaining the autograd path.
        self.device_cnn_modules = torch.device(args.device_cnn_modules)
        self.device = torch.device(args.device)

        n_input_channels = input_shape[0][0]  # 3 if it's RGB, 1 if it's in a gray scale
        assert n_input_channels in [1, 3], f"Invalid number of input channels: {n_input_channels}"
        self.cnn = to_cuda(
            nn.Sequential(
                nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
                nn.ReLU(),
                nn.Flatten(),
            ),
            self.device_cnn_modules,
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(
                to_cuda(torch.ones((1, *input_shape[0])).float(), self.device_cnn_modules)
            ).shape[1]

        self.linear = to_cuda(
            nn.Sequential(nn.Linear(n_flatten, self.features_dim), nn.ReLU()),
            self.device_cnn_modules,
        )

    def _flatten_frames(self, pixels: Tensor) -> Union[Tensor, IndexedFrames]:
        """Flatten images in rollout order without materializing a strided replay slice.

        Args:
            pixels: Raw images with trailing CHW axes, including views of a
                (batch, time, agent, C, H, W) rollout on the replay device.

        Returns:
            Flat images for contiguous rollouts, unrestricted CNNs and other layouts.
            A microbatched strided rollout gives one coordinate triple per frame
            referencing the original pixels.
        """
        if self.microbatch and pixels.ndim == 6 and not pixels.is_contiguous():
            # Dropping the first or final timestep leaves gaps between episodes.
            # Reshaping before splitting would make a full copy that even a small
            # checkpointed slice would keep alive. Index the supplied view itself
            # so offsets, singleton agent axes and compact crops stay aligned.
            axes = [torch.arange(size, device=pixels.device) for size in pixels.shape[:3]]
            return IndexedFrames(pixels, torch.cartesian_prod(*axes))
        return pixels.reshape(-1, *pixels.shape[-3:])

    def split_frames(
        self,
        pixels: Tensor,
        group_size: int,
    ) -> Iterator[Union[Tensor, IndexedFrames]]:
        """Preserve outer frame groups before applying the CNN limit within each group.

        Args:
            pixels: Images in batch, time, agent, CHW order.
            group_size: Positive number of consecutive frames per encoder call.

        Yields:
            Flat frame views or groups of coordinates suitable for ``forward``.
            With a positive limit, only the encoder gathers a group's pixels.
        """
        frames = self._flatten_frames(pixels)
        if isinstance(frames, IndexedFrames):
            for indices in frames.indices.split(group_size):
                yield IndexedFrames(frames.pixels, indices)
        else:
            yield from frames.split(group_size)

    def forward(self, observations: Union[Tensor, IndexedFrames]) -> Tensor:
        """Encode images while preserving their batch, time, and agent dimensions.

        Device transfers remain differentiable so the learner can optimize the CNN end to end.
        A positive frame limit splits strided rollout coordinates before gathering pixels
        and recomputes CNN activations during backward. Contiguous rollout frames can
        be read directly. Keep replay unchanged until the backward pass completes.

        Args:
            observations: Raw pixels in [0, 255] with trailing CHW axes or coordinates
                into the original rollout. Replay can omit centered zero padding.

        Returns:
            torch.Tensor: Features of shape ``(..., cnn_features_dim)`` on the learner
                device. Gradients propagate through the convolutional network.
        """
        if isinstance(observations, IndexedFrames):
            leading_shape = observations.indices.shape[:-1]
        else:
            leading_shape = observations.shape[:-3]
            observations = self._flatten_frames(observations)

        if isinstance(observations, IndexedFrames):
            # Explicit recurrent selections and strided rollouts share the same
            # gather inside each checkpoint. Preserve the requested feature layout.
            rows = observations.indices.reshape(-1, 3)
            encode = partial(self._encode_indexed, observations.pixels)
        else:
            rows = observations
            encode = self._encode
        if self.microbatch and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            # Splitting alone keeps every chunk's activations alive until backward.
            # Recurrent calls accumulate them across time even if each step fits the
            # limit. Checkpoint before transfer, padding and scaling so backward can
            # rebuild each chunk from the original, potentially compact replay pixels.
            # Non-reentrant checkpointing trains the CNN even with uint8 inputs that
            # cannot require gradients.
            # Indexed inputs save coordinates and a reference to the original rollout.
            # Gathering outside this boundary would pin every pixel group for backward.
            encode = partial(checkpoint, encode, use_reentrant=False)

        if self.microbatch and len(rows) > self.microbatch:
            features = torch.cat([encode(x) for x in rows.split(self.microbatch)])
        else:
            features = encode(rows)
        return to_cuda(features, self.device).reshape(*leading_shape, self.features_dim)

    def _encode_indexed(self, pixels: Tensor, indices: Tensor) -> Tensor:
        """Gather a bounded group of compact frames inside the checkpoint boundary.

        Args:
            pixels: Unmodified rollout with episode, time, agent and CHW axes.
            indices: One row per requested frame, with three coordinates per row.

        Returns:
            Trainable features in request order. Padding is encoded as a black
            image just as in a dense, zero-padded recurrent chunk.
        """
        episode, step, agent = indices.unbind(-1)
        images = pixels[episode, step, agent]
        # Advanced indexing owns its result. A sentinel can safely select the last
        # observation because we zero that private row before any CNN operation.
        images.masked_fill_(step.view(-1, 1, 1, 1) < 0, 0)
        return self._encode(images)

    def _normalize_pixels(self, images: Tensor) -> Tensor:
        """Convert a raw microbatch to the unit scale used by NatureCNN.

        Args:
            images: Full-resolution (frames, channels, height, width) pixels on the
                CNN device. A floating-point tensor can still hold raw intensities
                after concatenation with actions or other conditioning features.

        Returns:
            Floating-point pixels in [0, 1]. Only the private buffer created by
            converting bytes may be scaled in place. Float views can alias replay.
        """
        if images.dtype == torch.uint8:
            return images.to(dtype=self.cnn[0].weight.dtype).div_(255.0)
        return images / 255.0

    def _encode(self, images: Tensor) -> Tensor:
        """Restore and scale one microbatch after moving it to the CNN device.

        Args:
            images: One microbatch shaped (frames, channels, height, width).

        Returns:
            Differentiable features. The optimizer still sees the whole logical batch.
        """
        images = to_cuda(images, self.device_cnn_modules)
        images = restore_image_border(images, self.image_size)
        return self.linear(self.cnn(self._normalize_pixels(images)))


def encode_image_inputs(
    encoder: TrainableImageEncoder,
    inputs: Sequence[Union[Tensor, IndexedFrames, Sequence[Tensor]]],
) -> torch.Tensor:
    """Join trainable image features with the controller's optional vector inputs.

    Controllers keep pixels separate from previous actions and agent identifiers.
    Encoding preserves all leading dimensions, so the same operation supports one
    rollout step, a recurrent sequence, or a set of transformer tokens. The input
    container is not modified and can be reused by another network.

    Args:
        encoder (TrainableImageEncoder): CNN owned and optimized by the consuming network.
        inputs: Pair containing dense images or indexed frames and matching vector
            features with shape ``(..., D)``. An empty sequence denotes no extras.

    Returns:
        torch.Tensor: Concatenated features of shape ``(..., cnn_features_dim + D)``.
    """
    features = encoder(inputs[0])
    if len(inputs[1]) > 0:
        features = torch.cat((features, to_cuda(inputs[1], features.device)), dim=-1)
    return features


def encode_state_conditioned_images(
    observation_encoder: TrainableImageEncoder,
    state_encoder: TrainableImageEncoder,
    inputs: Sequence[Union[torch.Tensor, IndexedFrames, Sequence[torch.Tensor]]],
) -> torch.Tensor:
    """Encode local images and the global image state for ICES's intrinsic networks.

    Each network owns both encoders so its optimizer receives its own gradients.
    The global state is encoded once per environment, then its features are shared
    across the agent axis without copying the raw images for every agent.

    Args:
        observation_encoder (TrainableImageEncoder): Encoder of each agent's observation.
        state_encoder (TrainableImageEncoder): Encoder of the global state's agent images.
        inputs: Local (B, N) frames, state (B, S) frames and optional (B, N, D)
            vector features in that order. Both sets of frames can be dense CHW
            images or coordinates into the corresponding rollout.

    Returns:
        torch.Tensor: Features of shape ``(B, N, F + S * F + D)`` ordered as
            local observation, global state, and auxiliary vector inputs.
    """
    observations, states, extras = inputs
    local_features = observation_encoder(observations)
    state_features = state_encoder(states).flatten(start_dim=-2)
    state_features = state_features.unsqueeze(1).expand(-1, local_features.shape[1], -1)
    features = [local_features, state_features]
    if len(extras) > 0:
        features.append(to_cuda(extras, local_features.device))
    return torch.cat(features, dim=-1)


class TrainableImageDecoder(nn.Module):
    """Reconstruct image pixels with the transposed-convolution counterpart of NatureCNN.

    A linear projection creates the final convolutional feature maps. Three transposed
    convolutions restore the requested resolution, including non-square images. A state
    containing several agent images uses one projection and shared convolutional weights.
    The caller chooses the output activation and prediction loss.

    Args:
        input_dim (int): Width of the conditioning feature vector.
        output_shape (Tuple[int, ...]): Output shape ending in ``(C, H, W)``. Optional
            preceding dimensions identify images, such as ``(n_agents, C, H, W)``.
        args (SimpleNamespace): Settings specifying ``device_cnn_modules`` and ``device``.
    """

    def __init__(
        self, input_dim: int, output_shape: Tuple[int, ...], args: SimpleNamespace
    ) -> None:
        """Construct an image decoder with exact inverse spatial dimensions.

        Args:
            input_dim (int): Number of features supplied to each reconstruction.
            output_shape (Tuple[int, ...]): Image or image-stack dimensions to reconstruct.
            args (SimpleNamespace): CNN and learner device settings.

        Returns:
            None: Initializes the decoder and its trainable parameters.
        """
        super().__init__()
        self.output_shape = tuple(output_shape)
        self.device_cnn_modules = torch.device(args.device_cnn_modules)
        self.device = torch.device(args.device)
        channels, height, width = self.output_shape[-3:]
        self.n_images = int(np.prod(self.output_shape[:-3]))
        first = ((height - 8) // 4 + 1, (width - 8) // 4 + 1)
        second = tuple((size - 4) // 2 + 1 for size in first)
        self.spatial_shape = tuple(size - 2 for size in second)
        if min(self.spatial_shape) < 1:
            raise ValueError("Image dimensions are too small for the NatureCNN decoder.")
        self.projection = to_cuda(
            nn.Linear(input_dim, self.n_images * 64 * int(np.prod(self.spatial_shape))),
            self.device_cnn_modules,
        )
        self.deconvolution = to_cuda(
            nn.Sequential(
                nn.ReLU(),
                nn.ConvTranspose2d(64, 64, kernel_size=3),
                nn.ReLU(),
                nn.ConvTranspose2d(
                    64,
                    32,
                    kernel_size=4,
                    stride=2,
                    output_padding=tuple(a - ((b - 1) * 2 + 4) for a, b in zip(first, second)),
                ),
                nn.ReLU(),
                nn.ConvTranspose2d(
                    32,
                    channels,
                    kernel_size=8,
                    stride=4,
                    output_padding=tuple(
                        a - ((b - 1) * 4 + 8) for a, b in zip((height, width), first)
                    ),
                ),
            ),
            self.device_cnn_modules,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Decode conditioning features into image pixels without detaching gradients.

        Args:
            features (torch.Tensor): Features with shape ``(..., input_dim)``.

        Returns:
            torch.Tensor: Reconstructed pixels with shape ``(..., *output_shape)``
                on the learner device. Values are unbounded until the caller applies
                its task-specific output activation.
        """
        leading_shape = features.shape[:-1]
        maps = self.projection(to_cuda(features, self.device_cnn_modules))
        maps = maps.reshape(-1, 64, *self.spatial_shape)
        pixels = self.deconvolution(maps)
        return to_cuda(pixels, self.device).reshape(*leading_shape, *self.output_shape)
