using NidVerify.Api;
using NidVerify.Api.Options;

namespace NidVerify.Tests;

/// <summary>The OCR engines a request chooses, checked before Python runs.</summary>
public sealed class OcrEngineChoiceTests
{
    private static ModelOptions Models(string offered = "all") => new()
    {
        OcrEngines = "tesseract,orus",
        OcrEnginesOffered = offered,
        Upscaler = "fsrcnn",
        FaceDetectors = "faceaisharp",
        FaceMatchers = "faceaisharp",
        FacePassiveLiveness = "",
        FaceLivenessCheckers = "faceaisharp",
    };

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("  ")]
    public void A_request_naming_no_engine_runs_the_defaults(string? requested) =>
        Assert.Equal("tesseract,orus", ApiEndpoints.ChooseOcrEngines(requested, Models()));

    [Fact]
    public void Chosen_engines_keep_their_order_in_lower_case_without_repeats() =>
        Assert.Equal("mineru,tesseract", ApiEndpoints.ChooseOcrEngines(" MinerU, tesseract,mineru ,", Models()));

    [Fact]
    public void Engines_the_env_offers_are_accepted() =>
        Assert.Equal("orus", ApiEndpoints.ChooseOcrEngines("orus", Models("tesseract, orus")));

    [Theory]
    [InlineData("chandra", "tesseract,orus", "The OCR engine 'chandra' is not offered. Choose from: tesseract, orus.")]
    [InlineData("tesseract --version", "all", "An OCR engine id may hold only letters, digits and '-'.")]
    [InlineData("orus,--engines=chandra", "all", "An OCR engine id may hold only letters, digits and '-'.")]
    [InlineData("a,b,c,d,e,f,g,h,i,j,k,l,m", "all", "Choose at most 12 OCR engines.")]
    public void Other_choices_are_a_bad_request(string requested, string offered, string message)
    {
        var error = Assert.Throws<ApiException>(() => ApiEndpoints.ChooseOcrEngines(requested, Models(offered)));
        Assert.Equal(400, error.StatusCode);
        Assert.Equal(message, error.Message);
    }
}
