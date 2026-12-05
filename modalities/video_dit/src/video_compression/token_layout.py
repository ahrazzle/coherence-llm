"""Exact Motif space-time token address map."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .custody import canonical_sha256
from .folding import TokenGrid


@dataclass(frozen=True)
class TokenLayout:
    output_frames: int
    output_height: int
    output_width: int
    vae_temporal_factor: int
    vae_spatial_factor: int
    patch_temporal: int
    patch_height: int
    patch_width: int
    packing_order: str = "frame_row_column"

    def __post_init__(self) -> None:
        dimensions = (
            self.output_frames,
            self.output_height,
            self.output_width,
            self.vae_temporal_factor,
            self.vae_spatial_factor,
            self.patch_temporal,
            self.patch_height,
            self.patch_width,
        )
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("token-layout dimensions must be positive integers")
        if self.packing_order != "frame_row_column":
            raise ValueError("unsupported token packing order")
        if self.output_height % self.vae_spatial_factor or self.output_width % self.vae_spatial_factor:
            raise ValueError("output dimensions must divide by VAE spatial factor")
        latent_frames = (self.output_frames - 1) // self.vae_temporal_factor + 1
        latent_height = self.output_height // self.vae_spatial_factor
        latent_width = self.output_width // self.vae_spatial_factor
        if latent_frames % self.patch_temporal or latent_height % self.patch_height or latent_width % self.patch_width:
            raise ValueError("latent dimensions must divide by transformer patch")

    @property
    def grid(self) -> TokenGrid:
        return TokenGrid(
            ((self.output_frames - 1) // self.vae_temporal_factor + 1) // self.patch_temporal,
            (self.output_height // self.vae_spatial_factor) // self.patch_height,
            (self.output_width // self.vae_spatial_factor) // self.patch_width,
        )

    @property
    def digest(self) -> str:
        return canonical_sha256(asdict(self))

    def coordinate(self, token_index: int) -> tuple[int, int, int]:
        grid = self.grid
        if not 0 <= token_index < grid.size:
            raise IndexError("video token index outside layout")
        frame, remainder = divmod(token_index, grid.height * grid.width)
        row, column = divmod(remainder, grid.width)
        return frame, row, column

    def token_index(self, frame: int, row: int, column: int) -> int:
        return self.grid.flat_index(frame, row, column)


MOTIF_720P_LAYOUT = TokenLayout(
    output_frames=121,
    output_height=736,
    output_width=1280,
    vae_temporal_factor=4,
    vae_spatial_factor=8,
    patch_temporal=1,
    patch_height=2,
    patch_width=2,
)
