using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using NidVerify.Api;
using NidVerify.Api.Options;

namespace NidVerify.Tests;

/// <summary>Runs a fake nidverify package with the system Python, to test the process plumbing.</summary>
public sealed class PythonRunnerTests : IDisposable
{
    // Echoes its arguments and request; a --mode argument picks an exit code, bad output or a pause.
    private const string FakeMain = """
        import json, sys, time
        args = sys.argv[1:]
        request = sys.stdin.read()
        if "--mode=input" in args:
            print(json.dumps({"error": "bad image"})); sys.exit(2)
        if "--mode=crash" in args:
            print(json.dumps({"error": "engine broke"})); sys.exit(1)
        if "--mode=garbage" in args:
            print("not json"); sys.exit(0)
        if "--mode=slow" in args:
            time.sleep(30)
        print("log line", file=sys.stderr)
        print(json.dumps({"args": args, "request": json.loads(request) if request else None, "text": "ঠিকানা"}, ensure_ascii=False))
        """;

    private readonly string _dir = Directory.CreateTempSubdirectory("nidverify-test-").FullName;

    public PythonRunnerTests()
    {
        Directory.CreateDirectory(Path.Combine(_dir, "nidverify"));
        File.WriteAllText(Path.Combine(_dir, "nidverify", "__init__.py"), "");
        File.WriteAllText(Path.Combine(_dir, "nidverify", "__main__.py"), FakeMain);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private PythonRunner Runner(int timeoutSeconds = 30, string? dir = null) => new(
        new PythonOptions
        {
            PackageDir = dir ?? _dir,
            Executable = OperatingSystem.IsWindows() ? "python" : "python3",
            TimeoutSeconds = timeoutSeconds,
            MaxConcurrent = 1,
        },
        NullLogger<PythonRunner>.Instance);

    [Fact]
    public async Task Passes_arguments_and_the_request_and_returns_the_answer()
    {
        var answer = await Runner().RunAsync(
            ["ocr", "--engines=tesseract,mineru"], new { Front = new byte[] { 1, 2, 3 }, SamePerson = (bool?)null },
            queued: true, CancellationToken.None);

        using var doc = JsonDocument.Parse(answer);
        var root = doc.RootElement;
        Assert.Equal(["ocr", "--engines=tesseract,mineru"], root.GetProperty("args").EnumerateArray().Select(a => a.GetString()));
        // Bytes travel as base64, names in camelCase.
        Assert.Equal("AQID", root.GetProperty("request").GetProperty("front").GetString());
        Assert.Equal(JsonValueKind.Null, root.GetProperty("request").GetProperty("samePerson").ValueKind);
        Assert.Equal("ঠিকানা", root.GetProperty("text").GetString());
    }

    [Fact]
    public async Task Runs_without_a_request()
    {
        var answer = await Runner().RunAsync(["health"], null, queued: false, CancellationToken.None);
        using var doc = JsonDocument.Parse(answer);
        Assert.Equal(JsonValueKind.Null, doc.RootElement.GetProperty("request").ValueKind);
    }

    [Theory]
    [InlineData("--mode=input", 400, "bad image")]
    [InlineData("--mode=crash", 502, "engine broke")]
    [InlineData("--mode=garbage", 502, "unreadable")]
    public async Task Maps_failures_to_http_statuses(string mode, int status, string message)
    {
        var error = await Assert.ThrowsAsync<ApiException>(
            () => Runner().RunAsync(["ocr", mode], new { }, queued: true, CancellationToken.None));
        Assert.Equal(status, error.StatusCode);
        Assert.Contains(message, error.Message);
    }

    [Fact]
    public async Task Stops_a_command_that_runs_too_long()
    {
        var error = await Assert.ThrowsAsync<ApiException>(
            () => Runner(timeoutSeconds: 1).RunAsync(["ocr", "--mode=slow"], null, queued: true, CancellationToken.None));
        Assert.Equal(504, error.StatusCode);
    }

    [Fact]
    public async Task Reports_a_missing_package_folder()
    {
        var error = await Assert.ThrowsAsync<ApiException>(
            () => Runner(dir: Path.Combine(_dir, "missing")).RunAsync(["health"], null, false, CancellationToken.None));
        Assert.Equal(503, error.StatusCode);
        Assert.Contains("PYTHON_PACKAGE_DIR", error.Message);
    }

    [Fact]
    public void A_relative_executable_is_found_in_the_package_folder()
    {
        var runner = new PythonRunner(
            new PythonOptions { PackageDir = _dir, Executable = ".venv/bin/python", TimeoutSeconds = 1, MaxConcurrent = 1 },
            NullLogger<PythonRunner>.Instance);
        Assert.Equal(Path.GetFullPath(Path.Combine(_dir, ".venv/bin/python")), runner.Executable);
    }
}
