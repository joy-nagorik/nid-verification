using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Options;
using NidVerify.Api.Options;

namespace NidVerify.Api;

/// <summary>
/// The API's routes. Each one checks the upload, runs one Python command with the models chosen in .env (the OCR
/// engines may come with the request, from those .env offers) and answers with the command's JSON. The work (OCR,
/// best results, verification) is in the Python package.
/// </summary>
public static class ApiEndpoints
{
    private const int MaxFrames = 200;
    private const int MaxFrameBytes = 1024 * 1024;

    /// <summary>The most OCR engines one request may run (the catalog has fewer).</summary>
    public const int MaxOcrEngines = 12;

    public static void MapApiEndpoints(this IEndpointRouteBuilder api)
    {
        api.MapGet("/health", async (PythonRunner python, ModelOptions models, CancellationToken ct) =>
            Json(await python.RunAsync(
                [
                    "health",
                    $"--engines={models.OcrEnginesOffered}",
                    $"--default-engines={models.OcrEngines}",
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
                [FromForm] string? engines,
                PythonRunner python,
                ModelOptions models,
                IOptions<UploadOptions> upload,
                CancellationToken ct) =>
            {
                var chosen = ChooseOcrEngines(engines, models);
                var request = new
                {
                    Front = await ReadAsync(image, "NID image", upload.Value, ct),
                    Back = back is null ? null : await ReadAsync(back, "NID back image", upload.Value, ct),
                    Expected = ParseObject(expected, "expected"),
                };
                return Json(await python.RunAsync(
                    ["ocr", $"--engines={chosen}", $"--upscaler={models.Upscaler}"], request, queued: true, ct));
            })
            .DisableAntiforgery();

        // A KYC document besides the NID: an e-TIN certificate, a bank cheque or statement, or an income document.
        // Its pages (a PDF is turned into page images by the web app) are read with the same OCR engines.
        api.MapPost("/document", async (
                [FromForm] string? type,
                IFormFileCollection pages,
                [FromForm] string? nid,
                [FromForm] string? engines,
                PythonRunner python,
                ModelOptions models,
                IOptions<UploadOptions> upload,
                CancellationToken ct) =>
            {
                var documentType = CheckDocumentType(type);
                var chosen = ChooseOcrEngines(engines, models);
                var files = pages.GetFiles("pages");
                CheckPageCount(files.Count, upload.Value.MaxPages);
                var images = new List<byte[]>(files.Count);
                for (var i = 0; i < files.Count; i++)
                    images.Add(await ReadAsync(files[i], $"page {i + 1}", upload.Value, ct));
                var request = new { Pages = images, Nid = ParseObject(nid, "nid") };
                return Json(await python.RunAsync(
                    ["document", $"--type={documentType}", $"--engines={chosen}", $"--upscaler={models.Upscaler}"],
                    request, queued: true, ct));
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

    /// <summary>The documents the document route reads, by the id the Python command takes.</summary>
    public static readonly IReadOnlyList<string> DocumentTypes = ["etin", "bank", "income"];

    /// <summary>The document type in lower case; a 400 error for a missing or unknown one.</summary>
    public static string CheckDocumentType(string? type)
    {
        var value = type?.Trim().ToLowerInvariant() ?? "";
        return DocumentTypes.Contains(value)
            ? value
            : throw new ApiException(
                $"Choose the document type: {string.Join(", ", DocumentTypes)}.", StatusCodes.Status400BadRequest);
    }

    /// <summary>
    /// The OCR engines a request asks for (ids, comma-separated, run in that order), or .env's OCR_ENGINES when it names
    /// none. A 400 error for a malformed id, too many, or one OCR_ENGINES_OFFERED does not list; Python refuses ids that
    /// are not in its catalog.
    /// </summary>
    public static string ChooseOcrEngines(string? requested, ModelOptions models)
    {
        if (string.IsNullOrWhiteSpace(requested))
            return models.OcrEngines;
        var ids = Ids(requested);
        if (ids.Count > MaxOcrEngines)
            throw new ApiException($"Choose at most {MaxOcrEngines} OCR engines.", StatusCodes.Status400BadRequest);
        var malformed = ids.FirstOrDefault(id => id.Length > 40 || !id.All(c => c is (>= 'a' and <= 'z') or (>= '0' and <= '9') or '-'));
        if (malformed is not null)
            throw new ApiException("An OCR engine id may hold only letters, digits and '-'.", StatusCodes.Status400BadRequest);
        var offered = Ids(models.OcrEnginesOffered);
        if (!offered.SequenceEqual(["all"]))
        {
            var refused = ids.FirstOrDefault(id => !offered.Contains(id));
            if (refused is not null)
                throw new ApiException(
                    $"The OCR engine '{refused}' is not offered. Choose from: {string.Join(", ", offered)}.",
                    StatusCodes.Status400BadRequest);
        }
        return string.Join(',', ids);
    }

    /// <summary>Ids separated by commas, in lower case, without blanks or repeats, in order.</summary>
    private static List<string> Ids(string text) =>
        text.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
            .Select(id => id.ToLowerInvariant())
            .Distinct()
            .ToList();

    /// <summary>A 400 error unless there are between 1 and <paramref name="maxPages"/> pages.</summary>
    public static void CheckPageCount(int count, int maxPages)
    {
        if (count < 1 || count > maxPages)
            throw new ApiException($"Send between 1 and {maxPages} pages.", StatusCodes.Status400BadRequest);
    }

    /// <summary>
    /// A JSON object of field key to value, passed on to Python: the correct values of an NID, or the NID's names to
    /// compare a document with.
    /// </summary>
    public static JsonElement? ParseObject(string? json, string name)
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
            throw new ApiException($"'{name}' must be a JSON object of field values.", StatusCodes.Status400BadRequest);
        }
    }
}
