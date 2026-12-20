# NID Back Side and Address Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upload the back of the NID along with the front, and read the address from it with every selected OCR engine.

**Architecture:** `POST /api/nid/extract` takes an optional `back` file. `NidExtractionService` reads the front as before, then reads the back with the engine's Bangla passes; a new `NidParser.ParseAddress` turns the back text into an eighth field, `address`. The frontend gets two upload boxes and one **Extract data** button.

**Tech Stack:** ASP.NET Core (.NET 10), ImageSharp, xUnit; React 19, TypeScript, Vite, oxlint.

**Spec:** `docs/superpowers/specs/2026-12-01-nid-back-address-design.md`

## Global Constraints

- The back is optional. Without it the app behaves as before and the address is "not found".
- A back image must not change what is read from the front. No photo or signature is cut from the back, and it is not rotated (camera EXIF orientation is still applied by `ImageLoader`).
- Address field: key `address`, label `Address`, one Bangla line, digits kept as printed.
- Images stay in memory; nothing is written to disk.
- No new packages. The OCR and face services do not change.
- Test data uses invented names, addresses and numbers.
- Leave the untracked `scripts/install-vps.sh` alone; stage only the files each task names.

## Review Focus

1. An engine joins the address and the next item on one line (`…ঢাকা Blood Group: B+`): the address ends before it. (Task 1)
2. A noise line (`~ .`) between two address lines: it is skipped and the address continues. (Task 1)
3. Barcode or machine-readable text misread without `<`, after the address: it is not appended. (Task 1)
4. The wrong picture in the back box (for example the front again): address "not found", a warning, front fields unchanged. (Task 2)
5. The back read fails or times out: front results are still returned, with a warning. (Task 2)

---

### Task 1: Address parser

**Files:**
- Create: `backend/NidVerify.Api/Services/NidParser.Address.cs`
- Test: `backend/NidVerify.Tests/NidAddressTests.cs`

**Interfaces:**
- Consumes: `OcrPass(string Name, IReadOnlyList<OcrLine> Lines)`; the existing private helpers `Normalize` and `MostlyBangla` in the `NidParser` partial class.
- Produces: `public static NidField NidParser.ParseAddress(IReadOnlyList<OcrPass> backPasses)`. Always returns key `address`, label `Address`. When nothing is found: `Value` null, `Confidence` 0, `Valid` false.

- [ ] **Step 1: Write the failing tests**

```csharp
using NidVerify.Api.Models;
using NidVerify.Api.Services;

namespace NidVerify.Tests;

// All addresses below are invented test data.
public class NidAddressTests
{
    private const string First = "ঠিকানা: বাসা/হোল্ডিং: ১২/ক, গ্রাম/রাস্তা:";
    private const string Second = "নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭,";
    private const string Third = "উদাহরণগঞ্জ, ঢাকা";
    private const string Full =
        "বাসা/হোল্ডিং: ১২/ক, গ্রাম/রাস্তা: নমুনানগর, ডাকঘর: পরীক্ষাপুর - ১২০৭, উদাহরণগঞ্জ, ঢাকা";

    private static OcrPass Pass(double? confidence, params string[] lines) =>
        new("test", lines.Select((t, i) => new OcrLine(t, confidence, 0, i * 50, 500, 40)).ToList());

    private static NidField Parse(params string[] lines) => NidParser.ParseAddress([Pass(90, lines)]);

    [Fact]
    public void Joins_the_lines_after_the_label()
    {
        var field = Parse("এই কার্ডটি সরকারের সম্পত্তি", First, Second, Third, "রক্তের গ্রুপ / Blood Group: B+");

        Assert.Equal("address", field.Key);
        Assert.Equal("Address", field.Label);
        Assert.Equal(Full, field.Value);
        Assert.Equal(90, field.Confidence);
        Assert.True(field.Valid);
    }

    [Fact]
    public void Reads_a_label_on_its_own_line() =>
        Assert.Equal(Third, Parse("ঠিকানা:", Third).Value);

    [Theory]
    [InlineData("রক্তের গ্রুপ:")]
    [InlineData("Blood Group: Place of Birth: DHAKA")]
    [InlineData("জন্মস্থান: ঢাকা")]
    [InlineData("প্রদানের তারিখ: ০১/০১/২০২০")]
    [InlineData("Issue Date: 01 Jan 2020")]
    [InlineData("I<BGD123456789<0<<<<<<<<<<<<<<")]
    [InlineData("SAMPLE<<PERSON<<<<<<<<<<<<<<<<")]
    public void Stops_before_what_follows_the_address(string next) =>
        Assert.Equal(Third, Parse($"ঠিকানা: {Third}", next, "অন্য লেখা").Value);

    [Fact]
    public void Cuts_off_the_next_item_joined_to_the_same_line() =>
        Assert.Equal(Third, Parse($"ঠিকানা: {Third} Blood Group: B+", "অন্য লেখা").Value);

    [Fact]
    public void Skips_a_noise_line() =>
        Assert.Equal(Full, Parse(First, "~ .", Second, Third).Value);

    [Fact]
    public void Stops_at_misread_latin_text() =>
        Assert.Equal(Third, Parse($"ঠিকানা: {Third}", "IBGD1234 lllll", "অন্য লেখা").Value);

    [Fact]
    public void Takes_at_most_four_lines() =>
        Assert.Equal("এক দুই তিন চার", Parse("ঠিকানা: এক", "দুই", "তিন", "চার", "পাঁচ").Value);

    [Theory]
    [InlineData("রক্তের গ্রুপ:")]
    [InlineData("নাম: নমুনা ব্যক্তি")]
    [InlineData("ঠিকানা:")]
    public void Finds_nothing_without_an_address(string line)
    {
        var field = Parse(line);

        Assert.Null(field.Value);
        Assert.Equal(0, field.Confidence);
        Assert.False(field.Valid);
    }

    [Fact]
    public void Finds_nothing_without_a_back_image() => Assert.Null(NidParser.ParseAddress([]).Value);

    [Fact]
    public void Value_agreed_by_more_passes_wins()
    {
        var field = NidParser.ParseAddress(
        [
            Pass(80, "ঠিকানা: উদাহরণগঞ্জ, ঢাকা"),
            Pass(78, "ঠিকানা: উদাহরণগঞ্জ, ঢাকা"),
            Pass(95, "ঠিকানা: উদাহরণগজ, ঢাকা"),
        ]);

        Assert.Equal("উদাহরণগঞ্জ, ঢাকা", field.Value);
    }

    [Fact]
    public void Keeps_null_confidence() =>
        Assert.Null(NidParser.ParseAddress([Pass(null, $"ঠিকানা: {Third}")]).Confidence);
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `dotnet test backend/NidVerify.Tests --filter NidAddressTests`
Expected: build error, `NidParser` has no `ParseAddress`.

- [ ] **Step 3: Implement `ParseAddress` in `NidParser.Address.cs`**

Rules, per pass, on lines run through `Normalize`:

- Start at the first line matching `^[^\p{L}]{0,3}(?:বর্তমান\s*)?ঠিকানা?\s*[:;ঃ।.\-]*`; its remainder is the first line of the address.
- Cut a line at the first match of this stop pattern (case-insensitive), keep the text before it and end there: `রক্তের|রক্ত\s*গ্রুপ|Blood|জন্ম\s*স্থান|Place\s*of\s*Birth|প্রদানের|প্রদানকারী|Issue\s*Date|I<BGD|[A-Z0-9]*<<`
- End at a line that has ASCII letters and no Bangla characters (U+0980–U+09FF).
- Skip a line with no letters and no digits.
- Use at most 4 lines with content, counting the label line's remainder if it is not empty.
- Join with spaces, collapse whitespace, trim spaces and `, - : ; ।` from both ends.
- Discard a result with fewer than 2 characters in U+0985–U+09B9. `Valid` is `MostlyBangla(value)`.
- A pass's confidence is the average of its used lines' non-null confidences, or null.

Across passes, group equal values and order by: valid, number of passes, highest confidence, length (all descending).

- [ ] **Step 4: Run all API tests**

Run: `dotnet test backend/NidVerify.Tests`
Expected: PASS, including the 35 existing tests.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers backend/NidVerify.Api/Services/NidParser.Address.cs backend/NidVerify.Tests/NidAddressTests.cs
git commit -m "feat: parse the address from the back of the NID"
```

---

### Task 2: Read the back side in the API

**Files:**
- Modify: `backend/NidVerify.Api/Services/OcrEngines.cs` (record `OcrEngine`)
- Modify: `backend/NidVerify.Api/Models/Contracts.cs`
- Modify: `backend/NidVerify.Api/Services/NidExtractionService.cs`
- Modify: `backend/NidVerify.Api/Program.cs` (`/nid/extract`)
- Test: `backend/NidVerify.Tests/NidExtractionServiceTests.cs`

**Interfaces:**
- Consumes: `NidParser.ParseAddress` from Task 1.
- Produces:
  - `OcrEngine.BackPasses : IReadOnlyList<PassPlan>`: the passes whose `Languages` include `bn` and whose `Variant` is not `BesidePhoto`.
  - `public sealed record BackSide(CardImage Card, string RawText, IReadOnlyList<TextLine> Lines);`
  - `NidExtractionResponse` gains `BackSide? Back` directly after `Signature`.
  - `Task<NidExtractionResponse> ExtractAsync(Image<Rgb24> card, Image<Rgb24>? back, OcrEngine engine, CancellationToken ct)`
  - HTTP: multipart `image` (required) and `back` (optional). JSON adds `back` (null without a back image) and always has an `address` entry last in `fields`.

- [ ] **Step 1: Write the failing tests**

The front card is 1000×630 and the back 1000×500, so the fake OCR service can tell them apart by the height of the image it receives (Tesseract resizes to 2000 wide).

```csharp
using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using NidVerify.Api.Clients;
using NidVerify.Api.Models;
using NidVerify.Api.Services;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

namespace NidVerify.Tests;

// All names, addresses and numbers below are invented test data.
public class NidExtractionServiceTests
{
    private const int BackOcrHeight = 1000;

    /// <summary>Answers as the face service (no face) and as the OCR service.</summary>
    private sealed class FakeServices : HttpMessageHandler, IHttpClientFactory
    {
        public string[] FrontLines { get; init; } = ["NID No: 123 456 7890"];

        public string[] BackLines { get; init; } = ["ঠিকানা: উদাহরণগঞ্জ, ঢাকা"];

        public bool BackFails { get; init; }

        public int BackReads;

        public HttpClient CreateClient(string name) =>
            new(this, disposeHandler: false) { BaseAddress = new Uri($"http://{name}/") };

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            if (request.RequestUri!.AbsolutePath.EndsWith("faces/detect"))
                return Json(new { width = 1000, height = 630, rotation = 0, faces = Array.Empty<object>() });

            var form = (MultipartFormDataContent)request.Content!;
            var image = form.First(c => c.Headers.ContentDisposition!.Name!.Trim('"') == "image");
            var isBack = Image.Identify(await image.ReadAsByteArrayAsync(ct)).Height == BackOcrHeight;
            if (isBack) Interlocked.Increment(ref BackReads);
            if (isBack && BackFails) throw new HttpRequestException("refused");

            return Json(new
            {
                engine = new { name = "x", languages = Array.Empty<string>() },
                width = 2000,
                height = BackOcrHeight,
                lines = (isBack ? BackLines : FrontLines).Select((text, i) =>
                    new { text, confidence = 90, left = 0, top = i * 50, width = 500, height = 40 }),
                elapsedMs = 1,
                memory = new { processPeakMb = 10 },
            });
        }

        private static HttpResponseMessage Json(object body) => new(HttpStatusCode.OK)
        {
            Content = new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json"),
        };
    }

    private static async Task<NidExtractionResponse> Extract(FakeServices services, bool withBack = true)
    {
        var ocr = new OcrClient(services);
        var extraction = new NidExtractionService(
            new FaceClient(services), ocr, new ModelSlot(ocr, NullLogger<ModelSlot>.Instance),
            NullLogger<NidExtractionService>.Instance);
        using var card = new Image<Rgb24>(1000, 630);
        using var back = withBack ? new Image<Rgb24>(1000, 500) : null;
        return await extraction.ExtractAsync(card, back, OcrEngines.Tesseract, CancellationToken.None);
    }

    private static string? Value(NidExtractionResponse response, string key) =>
        response.Fields.Single(f => f.Key == key).Value;

    [Fact]
    public async Task Reads_the_address_from_the_back()
    {
        var services = new FakeServices();

        var response = await Extract(services);

        Assert.Equal("উদাহরণগঞ্জ, ঢাকা", Value(response, "address"));
        Assert.Equal("address", response.Fields[^1].Key);
        Assert.Equal("1234567890", Value(response, "nidNumber"));
        Assert.Equal("ঠিকানা: উদাহরণগঞ্জ, ঢাকা", response.Back!.RawText);
        Assert.Single(response.Back.Lines);
        Assert.Equal(1000, response.Back.Card.Width);
        Assert.Equal(2, services.BackReads);
    }

    [Fact]
    public async Task Works_without_a_back()
    {
        var services = new FakeServices();

        var response = await Extract(services, withBack: false);

        Assert.Null(response.Back);
        Assert.Null(Value(response, "address"));
        Assert.Equal(0, services.BackReads);
        Assert.DoesNotContain(response.Warnings, w => w.Contains("back"));
    }

    [Fact]
    public async Task Back_text_never_changes_the_front_fields()
    {
        var response = await Extract(new FakeServices { BackLines = ["NID No: 999 999 9999"] });

        Assert.Equal("1234567890", Value(response, "nidNumber"));
    }

    [Fact]
    public async Task Front_text_is_never_taken_as_the_address()
    {
        var response = await Extract(
            new FakeServices { FrontLines = ["ঠিকানা: সামনের লেখা"] }, withBack: false);

        Assert.Null(Value(response, "address"));
    }

    [Fact]
    public async Task A_back_without_an_address_warns()
    {
        var response = await Extract(new FakeServices { BackLines = ["NID No: 123 456 7890"] });

        Assert.Null(Value(response, "address"));
        Assert.Contains(
            "No address could be read from the back. Check that it is upright and sharp.", response.Warnings);
    }

    [Fact]
    public async Task A_failed_back_read_keeps_the_front()
    {
        var response = await Extract(new FakeServices { BackFails = true });

        Assert.Equal("1234567890", Value(response, "nidNumber"));
        Assert.Null(Value(response, "address"));
        Assert.Equal("", response.Back!.RawText);
        var warning = Assert.Single(response.Warnings, w => w.Contains("back"));
        Assert.StartsWith("The back side could not be read.", warning);
    }

    [Fact]
    public void Every_engine_reads_the_back_with_bangla() =>
        Assert.All(OcrEngines.All, engine =>
        {
            Assert.NotEmpty(engine.BackPasses);
            Assert.All(engine.BackPasses, pass =>
            {
                Assert.Contains("bn", pass.Languages.Split(','));
                Assert.NotEqual(CardVariant.BesidePhoto, pass.Variant);
            });
        });
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `dotnet test backend/NidVerify.Tests --filter NidExtractionServiceTests`
Expected: build error, no `BackPasses`, `Back` or four-argument `ExtractAsync`.

- [ ] **Step 3: Add `BackPasses` and `BackSide`** as given under Interfaces.

- [ ] **Step 4: Read the back in `NidExtractionService`**

- Read the back after the front passes have finished, inside the same `models.ReserveAsync` block. Queuing both at once would count the wait against each request's 300 s timeout.
- Resize to `engine.CardWidth` with the back's own aspect ratio and reuse `Preprocess`.
- Catch `ServiceException` from the back only: log it and add the warning `The back side could not be read. {message}`.
- When the back was read and has no address, add `No address could be read from the back. Check that it is upright and sharp.`
- Fields are `[.. NidParser.Parse(frontPasses), NidParser.ParseAddress(backPasses)]`. The existing "No NID fields could be read" and NID length warnings look at the front fields only.
- `BackSide.RawText` and `Lines` come from the first back pass, filtered and normalized like the front's; share one helper for both sides.
- `OcrElapsedMs` and `ElapsedMs` include the back. `Memory` is the larger of the two sides for each figure (the sides do not run at the same time, so do not add their workers). Back OCR warnings join `Warnings`.

- [ ] **Step 5: Accept `back` in `Program.cs`**

Add `IFormFile? back` to the endpoint; load it with `loader.LoadAsync(back, "NID back image", ct)` and dispose it. The request size limit already allows two files.

- [ ] **Step 6: Run all backend tests**

Run: `dotnet test backend/NidVerify.slnx`
Expected: PASS, no new warnings.

- [ ] **Step 7: Commit**

```bash
git add backend/NidVerify.Api backend/NidVerify.Tests/NidExtractionServiceTests.cs
git commit -m "feat: read the NID back side in the extract endpoint"
```

---

### Task 3: Two upload boxes and back results in the frontend

**Files:**
- Modify: `frontend/src/api.ts`
- Modify: `frontend/src/components/ImageInput.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/components/NidResult.tsx`
- Modify: `frontend/src/index.css` (only if the new headings need spacing)
- Modify: `README.md`

**Interfaces:**
- Consumes: the HTTP contract from Task 2.
- Produces:
  - `extractNid(front: File, back: File | null, engine: OcrEngineId, signal: AbortSignal)`
  - `NidExtraction.back: { card: { dataUrl: string; width: number; height: number }; rawText: string; lines: TextLine[] } | null`
  - `ImageInput`'s `action` prop becomes optional.

The Summary table, accuracy marking and **Copy JSON** list whatever fields the API returns, so `address` needs no change there.

- [ ] **Step 1: Update `api.ts`**; append `back` to the form only when there is one.

- [ ] **Step 2: Make `action` optional in `ImageInput.tsx`** and render its wrapper only when given.

- [ ] **Step 3: Update `App.tsx`**

- Rename the section heading to `NID card`.
- Two `ImageInput`s with `facing="environment"`, under the sub-headings `Front (required)` and `Back (optional)`. Labels: `Upload NID front` and `Upload NID back`. Back hint: `Click or drop. Keep it upright.` The front keeps its hint.
- One **Extract data** button below both, enabled as today (a front image and at least one engine).
- With a back but no front, show `Add the front image to extract data.`
- Changing or removing the back resets the extraction results, but not the face results. Face checks keep using the front only.

- [ ] **Step 4: Show the back in `NidResult.tsx`**

When `result.back` is set, under the front card in "Detected regions": the heading `Back`, the back image with its text boxes (following the same **Boxes** checkbox), and a `Raw OCR text (back)` disclosure.

- [ ] **Step 5: Update `README.md`**: the intro, "How extraction works" and the field list say that the back is optional and is read for the address only, must be upright, and that the address is one unsplit line.

- [ ] **Step 6: Build and lint**

Run: `cd frontend && npm run build && npm run lint`
Expected: both succeed with no new warnings.

- [ ] **Step 7: Check it in the running app**

Run `scripts/dev.sh` and open <http://localhost:5180>. Crop the two sides of `nid-samples/NID-ARIF-Front-and-Back-1-pdf-1-320.webp` into the scratchpad directory (not the repo) with `sips`.

Expected:
- Front only: results as before, Address "not found".
- Front and back: an Address row in Summary, the back image in each engine's tab, `address` in Copy JSON when read.
- Removing the back clears the results.

The sample is small, so judge that the flow works, not the reading accuracy. Report which engines read the address and which did not.

- [ ] **Step 8: Commit**

```bash
git add frontend/src README.md
git commit -m "feat: upload the NID back and show the address"
```
