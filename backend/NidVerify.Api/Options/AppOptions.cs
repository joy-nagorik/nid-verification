namespace NidVerify.Api.Options;

/// <summary>Where the Python package is and how to run it. From the .env file.</summary>
public sealed class PythonOptions
{
    /// <summary>The package folder; the command runs there. Relative paths start at the API's folder.</summary>
    public required string PackageDir { get; init; }

    /// <summary>The Python to run: a path (relative to <see cref="PackageDir"/>) or a command on the PATH.</summary>
    public required string Executable { get; init; }

    public required int TimeoutSeconds { get; init; }

    /// <summary>
    /// How many OCR, face or liveness commands may run at once. Each loads models, so the default is one; the others
    /// wait. Health checks do not wait.
    /// </summary>
    public required int MaxConcurrent { get; init; }

    public static PythonOptions From(IConfiguration config, string contentRoot)
    {
        var dir = Value(config, "PYTHON_PACKAGE_DIR", "../../services/nidverify");
        return new PythonOptions
        {
            PackageDir = Path.GetFullPath(dir, contentRoot),
            Executable = Value(config, "PYTHON_EXECUTABLE",
                OperatingSystem.IsWindows() ? @".venv\Scripts\python.exe" : ".venv/bin/python"),
            TimeoutSeconds = Number(config, "PYTHON_TIMEOUT_SECONDS", 3600),
            MaxConcurrent = Math.Max(1, Number(config, "PYTHON_MAX_CONCURRENT", 1)),
        };
    }

    internal static string Value(IConfiguration config, string key, string fallback) =>
        config[key] is { Length: > 0 } value ? value.Trim() : fallback;

    internal static int Number(IConfiguration config, string key, int fallback) =>
        int.TryParse(config[key], out var value) && value > 0 ? value : fallback;
}

/// <summary>
/// The models each request runs. From the .env file; clients choose only the OCR engines, from those offered.
/// </summary>
public sealed class ModelOptions
{
    /// <summary>
    /// OCR engine ids, comma-separated, run in this order when a request names none; the web app ticks them at first.
    /// </summary>
    public required string OcrEngines { get; init; }

    /// <summary>The OCR engine ids a request may choose from, comma-separated, or "all" for every engine.</summary>
    public required string OcrEnginesOffered { get; init; }

    /// <summary>How small card images are enlarged before OCR: fsrcnn, edsr, lanczos or off.</summary>
    public required string Upscaler { get; init; }

    public required string FaceDetectors { get; init; }

    public required string FaceMatchers { get; init; }

    /// <summary>One engine id, or empty for no passive liveness check.</summary>
    public required string FacePassiveLiveness { get; init; }

    public required string FaceLivenessCheckers { get; init; }

    public static ModelOptions From(IConfiguration config) => new()
    {
        OcrEngines = PythonOptions.Value(config, "OCR_ENGINES", "tesseract,orus"),
        OcrEnginesOffered = PythonOptions.Value(config, "OCR_ENGINES_OFFERED", "all"),
        Upscaler = PythonOptions.Value(config, "IMAGE_UPSCALER", "fsrcnn"),
        // An empty value turns that task off, so these keep an empty string.
        FaceDetectors = config["FACE_DETECTORS"]?.Trim() ?? "faceaisharp",
        FaceMatchers = config["FACE_MATCHERS"]?.Trim() ?? "faceaisharp",
        FacePassiveLiveness = config["FACE_PASSIVE_LIVENESS"]?.Trim() ?? "minifasnet",
        FaceLivenessCheckers = PythonOptions.Value(config, "FACE_LIVENESS_CHECKERS", "faceaisharp"),
    };
}

public sealed class UploadOptions
{
    public const string Section = "Upload";

    public int MaxFileSizeMb { get; set; } = 15;

    /// <summary>Pages of one document on the document route (a PDF's pages, or several photos).</summary>
    public int MaxPages { get; set; } = 5;
}
