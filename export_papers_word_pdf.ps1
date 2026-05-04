$ErrorActionPreference = "Stop"

$papersDir = "D:\BeerLLM\papers"
$pairs = @(
    @{
        Html = Join-Path $papersDir "BeerLLM_Paper_ZH.html"
        Docx = Join-Path $papersDir "BeerLLM_Paper_ZH.docx"
        Pdf  = Join-Path $papersDir "BeerLLM_Paper_ZH.pdf"
    },
    @{
        Html = Join-Path $papersDir "BeerLLM_Paper_EN.html"
        Docx = Join-Path $papersDir "BeerLLM_Paper_EN.docx"
        Pdf  = Join-Path $papersDir "BeerLLM_Paper_EN.pdf"
    },
    @{
        Html = Join-Path $papersDir "BeerLLM_Paper_ZH_Submission.html"
        Docx = Join-Path $papersDir "BeerLLM_Paper_ZH_Submission.docx"
        Pdf  = Join-Path $papersDir "BeerLLM_Paper_ZH_Submission.pdf"
    },
    @{
        Html = Join-Path $papersDir "BeerLLM_Paper_EN_Submission.html"
        Docx = Join-Path $papersDir "BeerLLM_Paper_EN_Submission.docx"
        Pdf  = Join-Path $papersDir "BeerLLM_Paper_EN_Submission.pdf"
    }
)

$word = New-Object -ComObject Word.Application
$word.Visible = $false

try {
    foreach ($pair in $pairs) {
        if (!(Test-Path $pair.Html)) {
            throw "HTML source not found: $($pair.Html)"
        }

        $doc = $word.Documents.Open($pair.Html)
        try {
            $doc.SaveAs([ref]$pair.Docx, [ref]16)
            $doc.SaveAs([ref]$pair.Pdf, [ref]17)
        }
        finally {
            $doc.Close()
        }
    }

    Write-Output "EXPORT_PAPERS_DONE"
    foreach ($pair in $pairs) {
        Write-Output $pair.Docx
        Write-Output $pair.Pdf
    }
}
finally {
    $word.Quit()
}
