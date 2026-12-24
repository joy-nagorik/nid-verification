using System.Text.Json;
using NidVerify.Api;

namespace NidVerify.Tests;

/// <summary>The document route's checks of its input, before Python runs.</summary>
public sealed class DocumentEndpointTests
{
    [Theory]
    [InlineData("etin", "etin")]
    [InlineData(" Bank ", "bank")]
    [InlineData("INCOME", "income")]
    public void Known_document_types_are_accepted_in_lower_case(string type, string expected) =>
        Assert.Equal(expected, ApiEndpoints.CheckDocumentType(type));

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("passport")]
    [InlineData("--engines=chandra")]
    public void Other_document_types_are_a_bad_request(string? type)
    {
        var error = Assert.Throws<ApiException>(() => ApiEndpoints.CheckDocumentType(type));
        Assert.Equal(400, error.StatusCode);
        Assert.Equal("Choose the document type: etin, bank, income.", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(6)]
    public void Too_few_or_too_many_pages_are_a_bad_request(int count)
    {
        var error = Assert.Throws<ApiException>(() => ApiEndpoints.CheckPageCount(count, 5));
        Assert.Equal("Send between 1 and 5 pages.", error.Message);
    }

    [Fact]
    public void One_to_the_limit_of_pages_are_fine()
    {
        ApiEndpoints.CheckPageCount(1, 5);
        ApiEndpoints.CheckPageCount(5, 5);
    }

    [Fact]
    public void The_nid_names_must_be_a_json_object()
    {
        Assert.Null(ApiEndpoints.ParseObject(null, "nid"));
        Assert.Equal(JsonValueKind.Object, ApiEndpoints.ParseObject("""{"nameEn":"SAMPLE PERSON"}""", "nid")?.ValueKind);
        var error = Assert.Throws<ApiException>(() => ApiEndpoints.ParseObject("[1]", "nid"));
        Assert.Equal("'nid' must be a JSON object of field values.", error.Message);
    }
}
