using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Options;
using NidVerify.Api.Options;

namespace NidVerify.Api;

/// <summary>
/// The API's routes. Each one checks the upload, runs one Python command with the models chosen in .env and answers
/// with the command's JSON. The work (model selection, OCR, best results, verification) is in the Python package.
/// </summary>
public static class ApiEndpoints
{
    private const int MaxFrames = 200;
    private const int MaxFrameBytes = 1024 * 1024;

    public static void MapApiEndpoints(this IEndpointRouteBuilder api)
    {
        api.MapGet("/health", async (PythonRunner python, ModelOptions models, CancellationToken ct) =>
            Json(await python.RunAsync(
                [
                    "health",
                    $"--engines={models.OcrEngines}",
                    $"--upscaler={models.Upscaler}",
                    $"--detectors={models.FaceDetectors}",
                    $"--matchers={models.FaceMatchers}",
                    $"--passive={models.FacePassiveLiveness}",
                    $"--checkers={models.FaceLivenessCheckers}",
                ],
                null, queued: false, ct)));

        // These endpoints take no cookies or credentials, so anti-forgery tokens do not apply.
        api.MapPost("/ocr", async (
                IFormFile image,
                IFormFile? back,
                [FromForm] string? expected,
                PythonRunner python,
                ModelOptions models,
                IOptions<UploadOptions> upload,
                CancellationToken ct) =>
            {
                var request = new
                {
                    Front = await ReadAsync(image, "NID image", upload.Value, ct),
                    Back = back is null ? null : await ReadAsync(back, "NID back image", upload.Value, ct),
                    Expected = ParseExpected(expected),
                };
                return Json(await python.RunAsync(
                    ["ocr", $"--engines={models.OcrEngines}", $"--upscaler={models.Upscaler}"], request, queued: true, ct));
            })
            .DisableAntiforgery();

        api.MapPost("/face", async (
                IFormFile? idImage,
                IFormFile? selfie,
                [FromForm] bool? samePerson,
                PythonRunner python,
                ModelOptions models,
                IOptions<UploadOptions> upload,
                CancellationToken ct) =>
            {
                if (idImage is null && selfie is null)
                    throw new ApiException("Send the NID image, your picture or both.", StatusCodes.Status400BadRequest);
                var request = new
                {
                    IdImage = idImage is null ? null : await ReadAsync(idImage, "NID image", upload.Value, ct),
                    Selfie = selfie is null ? null : await ReadAsync(selfie, "selfie", upload.Value, ct),
                    SamePerson = samePerson,
                };
                return Json(await python.RunAsync(
                    [
                        "face",
                        $"--detectors={models.FaceDetectors}",
                        $"--matchers={models.FaceMatchers}",
                        $"--passive={models.FacePassiveLiveness}",
                    ],
                    request, queued: true, ct));
            })
            .DisableAntiforgery();

        api.MapPost("/liveness", async (
                IFormFileCollection frames,
                [FromForm] string steps,
                [FromForm] bool? cameraLive,
                PythonRunner python,
                ModelOptions models,
                CancellationToken ct) =>
            {
                if (frames.Count is 0 or > MaxFrames)
                    throw new ApiException($"Send between 1 and {MaxFrames} camera frames.", StatusCodes.Status400BadRequest);
                if (frames.Any(f => f.Length is 0 or > MaxFrameBytes))
                    throw new ApiException("A camera frame is empty or larger than 1 MB.", StatusCodes.Status400BadRequest);

                var images = new List<byte[]>(frames.Count);
                foreach (var frame in frames)
                    images.Add(await BytesAsync(frame, ct));
                var request = new
                {
                    Frames = images,
                    Steps = steps.Split(',', StringSplitOptions.TrimEntries),
                    CameraLive = cameraLive,
                };
                return Json(await python.RunAsync(
                    ["liveness", $"--checkers={models.FaceLivenessCheckers}"], request, queued: true, ct));
            })
            .DisableAntiforgery();
    }

    /// <summary>The command's answer, passed on as it is.</summary>
    private static IResult Json(string body) => Results.Text(body, "application/json");

    /// <summary>The upload's bytes, which go to Python as base64. Nothing is written to disk.</summary>
    private static async Task<byte[]> ReadAsync(IFormFile file, string name, UploadOptions limits, CancellationToken ct)
    {
        if (file.Length == 0)
            throw new ApiException($"The {name} file is empty.", StatusCodes.Status400BadRequest);
        if (file.Length > limits.MaxFileSizeMb * 1024L * 1024L)
            throw new ApiException($"The {name} file is larger than {limits.MaxFileSizeMb} MB.", StatusCodes.Status400BadRequest);
        return await BytesAsync(file, ct);
    }

    private static async Task<byte[]> BytesAsync(IFormFile file, CancellationToken ct)
    {
        using var buffer = new MemoryStream((int)file.Length);
        await file.CopyToAsync(buffer, ct);
        return buffer.ToArray();
    }

    /// <summary>Correct values as a JSON object of field key to value, passed on to Python.</summary>
    private static JsonElement? ParseExpected(string? json)
    {
        if (string.IsNullOrWhiteSpace(json))
            return null;
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                throw new JsonException();
            return doc.RootElement.Clone();
        }
        catch (JsonException)
        {
            throw new ApiException("'expected' must be a JSON object of field values.", StatusCodes.Status400BadRequest);
        }
    }
}
