using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using NidVerify.Api.Options;

namespace NidVerify.Api;

/// <summary>A failed request, with the HTTP status to answer with.</summary>
public sealed class ApiException(string message, int statusCode) : Exception(message)
{
    public int StatusCode { get; } = statusCode;
}

/// <summary>
/// Runs <c>python -m nidverify &lt;command&gt;</c> in the package folder, writes the request as JSON to its stdin and
/// returns the JSON it prints. The process inherits this API's environment, so engine settings in .env reach it.
/// </summary>
public sealed class PythonRunner(PythonOptions options, ILogger<PythonRunner> logger)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private readonly SemaphoreSlim _gate = new(options.MaxConcurrent, options.MaxConcurrent);

    /// <summary>The Python to start: a path is taken relative to the package folder, a bare name from the PATH.</summary>
    public string Executable =>
        options.Executable.Contains('/') || options.Executable.Contains('\\')
            ? Path.GetFullPath(options.Executable, options.PackageDir)
            : options.Executable;

    /// <param name="arguments">The command and its options, after <c>-m nidverify</c>.</param>
    /// <param name="request">Written to stdin as JSON; null for none.</param>
    /// <param name="queued">Wait for the other model commands to finish first, so their models are not in memory together.</param>
    /// <returns>The JSON answer.</returns>
    public async Task<string> RunAsync(
        IReadOnlyList<string> arguments, object? request, bool queued, CancellationToken ct)
    {
        if (queued)
            await _gate.WaitAsync(ct);
        try
        {
            return await StartAsync(arguments, request, ct);
        }
        finally
        {
            if (queued)
                _gate.Release();
        }
    }

    private async Task<string> StartAsync(IReadOnlyList<string> arguments, object? request, CancellationToken ct)
    {
        if (!Directory.Exists(options.PackageDir))
        {
            throw new ApiException(
                $"The Python package folder {options.PackageDir} does not exist. Check PYTHON_PACKAGE_DIR in .env.",
                StatusCodes.Status503ServiceUnavailable);
        }

        var start = new ProcessStartInfo(Executable)
        {
            WorkingDirectory = options.PackageDir,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        start.ArgumentList.Add("-m");
        start.ArgumentList.Add("nidverify");
        foreach (var argument in arguments)
            start.ArgumentList.Add(argument);
        start.Environment["PYTHONIOENCODING"] = "utf-8";

        Process process;
        try
        {
            process = Process.Start(start) ?? throw new Win32Exception("The process did not start.");
        }
        catch (Win32Exception ex)
        {
            throw new ApiException(
                $"Could not run Python at {Executable}: {ex.Message}. Check PYTHON_EXECUTABLE in .env, and run " +
                "'uv sync' in the package folder.",
                StatusCodes.Status503ServiceUnavailable);
        }

        using (process)
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromSeconds(options.TimeoutSeconds));
            var timer = Stopwatch.StartNew();
            try
            {
                var stdout = process.StandardOutput.ReadToEndAsync(timeout.Token);
                var stderr = process.StandardError.ReadToEndAsync(timeout.Token);
                await WriteRequestAsync(process, request, timeout.Token);
                await process.WaitForExitAsync(timeout.Token);

                var output = await stdout;
                var log = await stderr;
                logger.LogInformation(
                    "python -m nidverify {Command} exited with {Code} after {Ms} ms",
                    arguments[0], process.ExitCode, timer.ElapsedMilliseconds);
                if (log.Length > 0)
                    logger.Log(process.ExitCode == 0 ? LogLevel.Debug : LogLevel.Warning, "Python log:\n{Log}", log.TrimEnd());

                return process.ExitCode switch
                {
                    0 => CheckJson(output),
                    2 => throw new ApiException(ErrorOf(output) ?? "The request was rejected.", StatusCodes.Status400BadRequest),
                    _ => throw new ApiException(
                        ErrorOf(output) ?? $"The Python command failed (exit code {process.ExitCode}). See the API log.",
                        StatusCodes.Status502BadGateway),
                };
            }
            catch (OperationCanceledException)
            {
                process.Kill(entireProcessTree: true);
                if (ct.IsCancellationRequested)
                    throw;
                throw new ApiException(
                    $"The Python command did not finish within {options.TimeoutSeconds} s (PYTHON_TIMEOUT_SECONDS).",
                    StatusCodes.Status504GatewayTimeout);
            }
        }
    }

    private static async Task WriteRequestAsync(Process process, object? request, CancellationToken ct)
    {
        try
        {
            if (request is not null)
                await JsonSerializer.SerializeAsync(process.StandardInput.BaseStream, request, Json, ct);
            process.StandardInput.Close();
        }
        catch (IOException)
        {
            // Python exited early; its exit code and answer explain why.
        }
    }

    private static string CheckJson(string output)
    {
        try
        {
            using var _ = JsonDocument.Parse(output);
            return output;
        }
        catch (JsonException)
        {
            throw new ApiException("The Python command sent an unreadable answer.", StatusCodes.Status502BadGateway);
        }
    }

    private static string? ErrorOf(string output)
    {
        try
        {
            using var doc = JsonDocument.Parse(output);
            return doc.RootElement.ValueKind == JsonValueKind.Object
                   && doc.RootElement.TryGetProperty("error", out var error)
                   && error.ValueKind == JsonValueKind.String
                ? error.GetString()
                : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
