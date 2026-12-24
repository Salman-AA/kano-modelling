"""Pydantic data models shared across API routes, jobs, and pipeline modules."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


FidelityStatus = Literal["high", "review", "low"]
ReviewDecision = Literal["pending", "approved", "needs_review", "rejected"]
JobStatus = Literal[
    "queued",
    "segmenting",
    "conditioning",
    "generating",
    "validating",
    "completed",
    "partial_review_needed",
    "failed",
]
ModelGender = Literal["male", "female"]
ModelPresentation = Literal["editorial_female", "editorial_male", "studio_form"]
ExportFormat = Literal["png", "jpeg", "webp"]
ExportSize = Literal["original", "square", "editorial", "story"]


class ColorSwatch(BaseModel):
    hex: str
    rgb: list[int]
    coverage: float = Field(ge=0.0, le=1.0)


class PresetScene(BaseModel):
    id: str
    name: str
    category: str
    description: str
    lighting_tone: str
    accent_hex: str
    scene_prompt: str
    fidelity_prompt: str
    negative_prompt: str
    preview_gradient: list[str]


class UploadAngleInfo(BaseModel):
    role: Literal["primary", "back", "detail"]
    filename: str
    width: int
    height: int
    size_bytes: int
    url: str


class UploadRecord(BaseModel):
    upload_id: str
    created_at: datetime
    expires_at: datetime
    storage_backend: str
    exif_stripped: bool = True
    no_training_guaranteed: bool = True
    primary: UploadAngleInfo
    extra_views: list[UploadAngleInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FidelityMetrics(BaseModel):
    """Multi-signal garment fidelity audit between input garment and output."""

    ssim: float = Field(ge=0.0, le=1.0)
    color_match: float = Field(ge=0.0, le=1.0)
    edge_correlation: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=100.0)
    mean_color_delta: float = Field(ge=0.0)
    status: FidelityStatus
    engine: str
    explanation: str
    diff_heatmap_url: str | None = None
    detail_edge_preservation: float | None = Field(default=None, ge=0.0, le=1.0)
    silhouette_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    background_leak_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    gender_requested: ModelGender | None = None
    gender_check_status: str = "not_evaluated"
    quality_flags: list[str] = Field(default_factory=list)


class VariantResult(BaseModel):
    variant_id: str
    preset_id: str
    preset_name: str
    prompt_used: str
    negative_prompt_used: str
    conditioning_strength: float
    provider_used: str
    is_live_ai: bool
    image_url: str | None = None
    width: int = 0
    height: int = 0
    generation_ms: int = 0
    attempt: int = 1
    model_gender: ModelGender | None = None
    metrics: FidelityMetrics | None = None
    review_decision: ReviewDecision = "pending"
    review_notes: str = ""
    warnings: list[str] = Field(default_factory=list)


class CreateJobRequest(BaseModel):
    upload_id: str
    preset_ids: list[str] = Field(min_length=1, max_length=5)
    custom_prompt: str | None = Field(default=None, max_length=400)
    conditioning_strength: float = Field(default=0.92, ge=0.5, le=1.0)
    model_gender: ModelGender | None = None
    model_presentation: ModelPresentation | None = None


class RegenerateVariantRequest(BaseModel):
    conditioning_strength: float = Field(default=0.97, ge=0.5, le=1.0)
    custom_prompt: str | None = Field(default=None, max_length=400)
    model_gender: ModelGender | None = None
    model_presentation: ModelPresentation | None = None


class ReviewVariantRequest(BaseModel):
    decision: ReviewDecision
    notes: str = Field(default="", max_length=500)


class JobRecord(BaseModel):
    job_id: str
    upload_id: str
    status: JobStatus
    progress_percent: int = Field(ge=0, le=100)
    current_stage_message: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    provider_used: str
    is_live_ai: bool
    conditioning_strength: float
    model_gender: ModelGender | None = None
    model_presentation: ModelPresentation
    segmented_url: str | None = None
    mask_url: str | None = None
    edge_map_url: str | None = None
    dominant_colors: list[ColorSwatch] = Field(default_factory=list)
    segmentation_engine: str | None = None
    segmentation_coverage: float | None = None
    background_leak_ratio: float | None = None
    detail_crop_names: list[str] = Field(default_factory=list)
    condition_notes: list[str] = Field(default_factory=list)
    variants: list[VariantResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    storage_backend: str
    ai_provider: str
    is_live_ai: bool
    retention_hours: int
    max_upload_mb: int
    https_enforced: bool
    no_training_opt_out: bool
    available_upgrades: dict[str, bool]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=8)


class ChatResponse(BaseModel):
    reply: str
    model: str
    support_url: str
