using Microsoft.Extensions.Configuration;
using NidVerify.Api;
using NidVerify.Api.Options;

namespace NidVerify.Tests;

public sealed class EnvFileTests
{
    [Fact]
    public void Parses_keys_values_quotes_and_comments()
    {
        var parsed = EnvFile.Parse(
        [
            "# a comment",
            "",
            "OCR_ENGINES=tesseract,mineru",
            "export PYTHON_EXECUTABLE = .venv/bin/python ",
            "PYTHON_PACKAGE_DIR=\"../my dir # not a comment\"",
            "FACE_PASSIVE_LIVENESS=",
            "IMAGE_UPSCALER=edsr # slower",
            "not a line",
        ]).ToList();

        Assert.Equal(
        [
            ("OCR_ENGINES", "tesseract,mineru"),
            ("PYTHON_EXECUTABLE", ".venv/bin/python"),
            ("PYTHON_PACKAGE_DIR", "../my dir # not a comment"),
            ("FACE_PASSIVE_LIVENESS", ""),
            ("IMAGE_UPSCALER", "edsr"),
        ], parsed);
    }

    [Fact]
    public void An_environment_variable_wins_over_the_file()
    {
        var key = "NIDVERIFY_TEST_" + Guid.NewGuid().ToString("N");
        var file = Path.GetTempFileName();
        try
        {
            File.WriteAllLines(file, [$"{key}=from-file", $"{key}_OTHER=set"]);
            Environment.SetEnvironmentVariable(key, "from-env");

            var set = EnvFile.Load(file);

            Assert.Equal("from-env", Environment.GetEnvironmentVariable(key));
            Assert.Equal("set", Environment.GetEnvironmentVariable($"{key}_OTHER"));
            Assert.Equal([$"{key}_OTHER"], set);
        }
        finally
        {
            Environment.SetEnvironmentVariable(key, null);
            Environment.SetEnvironmentVariable($"{key}_OTHER", null);
            File.Delete(file);
        }
    }

    [Fact]
    public void A_missing_file_sets_nothing() => Assert.Empty(EnvFile.Load(Path.Combine(Path.GetTempPath(), "none.env")));

    [Fact]
    public void Options_come_from_the_env_keys_with_defaults()
    {
        var config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["PYTHON_PACKAGE_DIR"] = "../../services/nidverify",
            ["OCR_ENGINES"] = "mineru",
            ["FACE_PASSIVE_LIVENESS"] = "",
        }).Build();

        var python = PythonOptions.From(config, "/srv/app/backend/NidVerify.Api");
        var models = ModelOptions.From(config);

        Assert.Equal(Path.GetFullPath("/srv/app/services/nidverify"), python.PackageDir);
        Assert.Equal(3600, python.TimeoutSeconds);
        Assert.Equal(1, python.MaxConcurrent);
        Assert.Equal("mineru", models.OcrEngines);
        Assert.Equal("fsrcnn", models.Upscaler);
        // An empty value turns the task off; a missing one keeps the default.
        Assert.Equal("", models.FacePassiveLiveness);
        Assert.Equal("faceaisharp", models.FaceDetectors);
    }
}
