namespace NidVerify.Api;

/// <summary>
/// Reads a .env file of KEY=VALUE lines into environment variables, before the app reads its configuration.
/// A variable already set in the environment wins, so a deployment can override any line.
/// </summary>
public static class EnvFile
{
    /// <returns>The keys it set.</returns>
    public static IReadOnlyList<string> Load(string path)
    {
        if (!File.Exists(path))
            return [];

        var set = new List<string>();
        foreach (var (key, value) in Parse(File.ReadAllLines(path)))
        {
            if (Environment.GetEnvironmentVariable(key) is not null)
                continue;
            Environment.SetEnvironmentVariable(key, value);
            set.Add(key);
        }

        return set;
    }

    /// <summary>
    /// Blank lines and lines starting with # are skipped. "export " is allowed. Values may be quoted with ' or ";
    /// an unquoted value ends at " #".
    /// </summary>
    public static IEnumerable<(string Key, string Value)> Parse(IEnumerable<string> lines)
    {
        foreach (var raw in lines)
        {
            var line = raw.Trim();
            if (line.Length == 0 || line.StartsWith('#'))
                continue;
            if (line.StartsWith("export ", StringComparison.Ordinal))
                line = line["export ".Length..].TrimStart();

            var equals = line.IndexOf('=');
            if (equals <= 0)
                continue;

            var key = line[..equals].Trim();
            var value = line[(equals + 1)..].Trim();
            if (value.Length >= 2 && (value[0] == '"' || value[0] == '\'') && value[^1] == value[0])
            {
                value = value[1..^1];
            }
            else
            {
                var comment = value.IndexOf(" #", StringComparison.Ordinal);
                if (comment >= 0)
                    value = value[..comment].TrimEnd();
            }

            yield return (key, value);
        }
    }
}
