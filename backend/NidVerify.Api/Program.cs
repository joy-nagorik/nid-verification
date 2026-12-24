using Microsoft.AspNetCore.Diagnostics;
using Microsoft.AspNetCore.Http.Features;
using NidVerify.Api;
using NidVerify.Api.Options;

var builder = WebApplication.CreateBuilder(args);

// .env next to the project: the Python package folder and the models to run. Real environment variables win.
EnvFile.Load(Path.Combine(builder.Environment.ContentRootPath, ".env"));
builder.Configuration.AddEnvironmentVariables();

builder.Services.Configure<UploadOptions>(builder.Configuration.GetSection(UploadOptions.Section));
builder.Services.AddSingleton(PythonOptions.From(builder.Configuration, builder.Environment.ContentRootPath));
builder.Services.AddSingleton(ModelOptions.From(builder.Configuration));
builder.Services.AddSingleton<PythonRunner>();

var upload = builder.Configuration.GetSection(UploadOptions.Section).Get<UploadOptions>() ?? new UploadOptions();
// The largest request: the NID's two sides, or a document's pages, at the file size limit each.
var maxRequestBytes = (upload.MaxFileSizeMb * (long)Math.Max(2, upload.MaxPages) + 1) * 1024 * 1024;
builder.WebHost.ConfigureKestrel(k => k.Limits.MaxRequestBodySize = maxRequestBytes);
builder.Services.Configure<FormOptions>(f =>
{
    f.MultipartBodyLengthLimit = maxRequestBytes;
    // Keep uploads in memory instead of spooling ID images to temp files.
    f.MemoryBufferThreshold = (int)Math.Min(maxRequestBytes, int.MaxValue);
});
builder.Services.AddProblemDetails();

var app = builder.Build();

app.UseExceptionHandler(errors => errors.Run(async context =>
{
    var error = context.Features.Get<IExceptionHandlerFeature>()?.Error;
    var (status, detail) = error switch
    {
        ApiException e => (e.StatusCode, e.Message),
        BadHttpRequestException e => (e.StatusCode, "The request was invalid or too large."),
        _ => (StatusCodes.Status500InternalServerError, "Unexpected server error. See the API log."),
    };

    await Results.Problem(detail: detail, statusCode: status).ExecuteAsync(context);
}));

var python = app.Services.GetRequiredService<PythonOptions>();
var models = app.Services.GetRequiredService<ModelOptions>();
app.Logger.LogInformation(
    "Python package {Dir}; OCR {Ocr}; face {Detectors} / {Matchers} / {Passive} / {Checkers}",
    python.PackageDir, models.OcrEngines, models.FaceDetectors, models.FaceMatchers,
    models.FacePassiveLiveness, models.FaceLivenessCheckers);

app.MapGroup("/api").MapApiEndpoints();

app.Run();
