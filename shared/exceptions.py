class FitCheckException(Exception):
    """Base exception for all FitCheck errors"""
    def __init__(
        self,
        message: str,
        code: str = "FITCHECK_ERROR",
        status_code: int = 500,
        headers: dict | None = None
    ):
        self.message = message
        self.code = code
        self.status_code = status_code
        # Optional HTTP response headers, e.g. {"Retry-After": "5"} on a 503.
        self.headers = headers
        super().__init__(message)


# -- Image Validation ------------------------------
class ImageTooLargeError(FitCheckException):
    """Image exceeds maximum allowed size"""
    def __init__(self, message="Image too large. Maximum size is 10MB."):
        super().__init__(message, code="IMAGE_TOO_LARGE", status_code=400)

class InvalidImageFormatError(FitCheckException):
    """Image format not supported"""
    def __init__(self, message="Invalid format. Please upload a JPEG, PNG or WEBP."):
        super().__init__(message, code="INVALID_IMAGE_FORMAT", status_code=400)

class BlurryImageError(FitCheckException):
    """Image is too blurry to process"""
    def __init__(self, message="Image is too blurry. Please take a clearer photo."):
        super().__init__(message, code="BLURRY_IMAGE", status_code=400)


# -- AI ------------------------------
class AIAnalysisError(FitCheckException):
    """GPT-4o analysis failed"""
    def __init__(self, message="AI analysis failed. Please try again."):
        super().__init__(message, code="AI_ANALYSIS_ERROR", status_code=500)

class BackgroundRemovalError(FitCheckException):
    """Background removal failed"""
    def __init__(self, message="Background removal failed. Please try again."):
        super().__init__(message, code="BACKGROUND_REMOVAL_ERROR", status_code=500)

class BackgroundRemovalUnavailableError(FitCheckException):
    """B22 (2026-12-13): the background remover (fal Bria) didn't answer after its retries.
    Nothing was stored. No weaker remover is used instead (quality first): try again later."""
    def __init__(self, message="Background removal is busy right now. Please try again in a minute."):
        super().__init__(message, code="BACKGROUND_REMOVAL_BUSY", status_code=503,
                         headers={"Retry-After": "30"})

class OpenAIConnectionError(FitCheckException):
    """Cannot connect to OpenAI"""
    def __init__(self, message="AI service unavailable. Please try again later."):
        super().__init__(message, code="OPENAI_CONNECTION_ERROR", status_code=503)


# -- Storage ------------------------------
class StorageError(FitCheckException):
    """S3 upload or delete failed"""
    def __init__(self, message="Storage operation failed. Please try again."):
        super().__init__(message, code="STORAGE_ERROR", status_code=500)


# -- Avatar ------------------------------
class AvatarNotFoundError(FitCheckException):
    """Avatar doesn't exist for this user"""
    def __init__(self, message="Avatar not found. Please set up your avatar first."):
        super().__init__(message, code="AVATAR_NOT_FOUND", status_code=404)


# -- Wardrobe ------------------------------
class ClothingItemNotFoundError(FitCheckException):
    """Closet item doesn't exist"""
    def __init__(self, message="Clothing item not found."):
        super().__init__(message, code="CLOTHING_ITEM_NOT_FOUND", status_code=404)

class FreeTierLimitError(FitCheckException):
    """Free user hit 30 item limit"""
    def __init__(self, message="You've reached the free tier limit of 30 items. Upgrade to Premium for unlimited storage."):
        super().__init__(message, code="FREE_TIER_LIMIT", status_code=403)

class DuplicateClothingItemError(FitCheckException):
    """Same item already exists in wardrobe"""
    def __init__(self, message="This item already exists in your wardrobe."):
        super().__init__(message, code="DUPLICATE_ITEM", status_code=409)


# -- Garment upload gate (B21, 2026-12-04) ------------------------------
class GarmentGateRefusedError(FitCheckException):
    """The upload gate refused the photo (422). code is one of:
    PHOTO_TOO_BLURRY, PHOTO_TOO_DARK, GARMENT_ON_PERSON, GARMENT_NOT_DETECTED,
    GARMENT_MULTIPLE, GARMENT_NOT_SUPPORTED."""
    def __init__(self, code: str, message: str):
        super().__init__(message, code=code, status_code=422)

class GarmentGateUnavailableError(FitCheckException):
    """The local person check itself failed. Fail closed: nothing is sent outside."""
    def __init__(self, message="We couldn't check this photo. Please try again."):
        super().__init__(message, code="GARMENT_GATE_UNAVAILABLE", status_code=503,
                         headers={"Retry-After": "5"})

class ClosureInvalidError(FitCheckException):
    """PATCH closure_type / closure_extent not allowed."""
    def __init__(self, message="closure_type must be buttons, zip, none or unknown; "
                               "buttons and zip need closure_extent full or placket."):
        super().__init__(message, code="CLOSURE_INVALID", status_code=400)

class MaterialInvalidError(FitCheckException):
    """PATCH material not in the word list."""
    def __init__(self, message="Unknown material."):
        super().__init__(message, code="MATERIAL_INVALID", status_code=400)


# -- Subscription ------------------------------
class PremiumFeatureError(FitCheckException):
    """Feature requires premium subscription"""
    def __init__(self, message="This feature requires a FitCheck Premium subscription."):
        super().__init__(message, code="PREMIUM_REQUIRED", status_code=403)

class SubscriptionExpiredError(FitCheckException):
    """Subscription has expired"""
    def __init__(self, message="Your subscription has expired. Please renew to continue."):
        super().__init__(message, code="SUBSCRIPTION_EXPIRED", status_code=403)


# -- Auth ------------------------------
class AuthenticationError(FitCheckException):
    """Authentication failed"""
    def __init__(self, message="Authentication failed. Please log in again."):
        super().__init__(message, code="AUTHENTICATION_ERROR", status_code=401)

class AuthorizationError(FitCheckException):
    """User not authorized for this action"""
    def __init__(self, message="You are not authorized to perform this action."):
        super().__init__(message, code="AUTHORIZATION_ERROR", status_code=403)


# -- Rate Limiting ------------------------------
class RateLimitExceededError(FitCheckException):
    """Too many requests"""
    def __init__(self, message="Too many requests. Please wait a moment and try again."):
        super().__init__(message, code="RATE_LIMIT_EXCEEDED", status_code=429)
        
class GarmentUnsupportedError(FitCheckException):
    """Garment representation built successfully, but shoulders_available
    is False - expected V1 capability gap, not a server error."""
    def __init__(self, message="This garment is not supported by the current try-on fitting pipeline."):
        super().__init__(message, code="GARMENT_UNSUPPORTED", status_code=409)

# -- UPLOAD-SAFE-1 (2026-12-17): drafts + safe retries ------------------------
class ItemIsDraftError(FitCheckException):
    """The piece is a draft (not kept yet); only GET / PATCH / keep / DELETE work on it."""
    def __init__(self, message="Add it to your closet first."):
        super().__init__(message, code="ITEM_IS_DRAFT", status_code=409)

class RequestInProgressError(FitCheckException):
    """Same Idempotency-Key while the first request is still running."""
    def __init__(self, message="This photo is still being processed. Please wait a moment."):
        super().__init__(message, code="REQUEST_IN_PROGRESS", status_code=409,
                         headers={"Retry-After": "5"})

class IdempotencyKeyReusedError(FitCheckException):
    """Same Idempotency-Key with a different photo or endpoint."""
    def __init__(self, message="This request key was already used for a different photo."):
        super().__init__(message, code="IDEMPOTENCY_KEY_REUSED", status_code=422)

class IdempotencyKeyInvalidError(FitCheckException):
    """The Idempotency-Key header is empty, too long or has odd characters."""
    def __init__(self, message="Idempotency-Key must be 1-64 letters, digits, '-' or '_'."):
        super().__init__(message, code="IDEMPOTENCY_KEY_INVALID", status_code=400)

class PostSnapshotFailedError(FitCheckException):
    """POST-SNAPSHOT-1: copying a post's pieces failed - nothing was published."""
    def __init__(self, message="We couldn't publish this post right now. Please try again."):
        super().__init__(message, code="POST_SNAPSHOT_FAILED", status_code=503,
                         headers={"Retry-After": "5"})


# CLOSET-CLEAN-1 (2026-12-18): the tidied closet picture
class TidyNotReadyError(FitCheckException):
    def __init__(self, message="This tidied picture isn't ready yet."):
        super().__init__(message, code="TIDY_NOT_READY", status_code=409)


class TidyLimitError(FitCheckException):
    def __init__(self, message="You've already tried another version of this photo."):
        super().__init__(message, code="TIDY_LIMIT", status_code=409)


class TidyQuotaError(FitCheckException):
    def __init__(self, message="You've used your tidies for now."):
        super().__init__(message, code="TIDY_QUOTA", status_code=429)


class TidyNotAllowedError(FitCheckException):
    def __init__(self, message="This photo can't be tidied. Retake it to get a tidied picture."):
        super().__init__(message, code="TIDY_NOT_ALLOWED", status_code=422)
