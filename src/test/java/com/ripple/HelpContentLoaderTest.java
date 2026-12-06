package com.ripple;

import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class HelpContentLoaderTest {

    @Test
    void everyHelpPageIsPackagedAndRenders() {
        Map<String, String> pages = HelpContentLoader.loadAllHelpContent();
        assertTrue(pages.size() >= 9, "tabs: " + pages.keySet());
        assertEquals("Getting Started", pages.keySet().iterator().next());
        for (Map.Entry<String, String> page : pages.entrySet()) {
            assertFalse(page.getValue().contains("This help page is missing"), page.getKey() + " not packaged");
            String html = HelpContentLoader.toHtmlBody(page.getValue());
            assertTrue(html.startsWith("<h1>"), page.getKey() + " has no title: " + html.substring(0, 40));
            assertTrue(html.contains("<h2>"), page.getKey() + " has no sections");
        }
    }

    @Test
    void helpMentionsTheFeaturesNewUsersAskAbout() {
        String all = String.join(" ", HelpContentLoader.loadAllHelpContent().values()).replaceAll("\\s+", " ");
        for (String topic : new String[]{"RIPTIDE", "Full-Blend (legacy)", "Divide", "Trim start or end",
                "Import tracks from another tracker", "man_track.txt", "Update",
                "Tools > Restart tracking engine", "quickstart.bat", "Download ZIP", "autosave",
                "Interactive tutorial", "TrackMate", "Track statistics", "Check tracks for problems",
                "Set scale and frame interval", "Annotation activity", "ripple_activity.py"}) {
            assertTrue(all.toLowerCase().contains(topic.toLowerCase()), "help does not mention " + topic);
        }
        assertFalse(all.contains("Server > Restart Server"), "help points to a menu that does not exist");
    }

    @Test
    void convertsTheTextFormat() {
        String text = String.join("\n",
            "PAGE TITLE",
            "",
            "SECTION ONE",
            "",
            "A paragraph that",
            "continues here & uses <angle> brackets.",
            "",
            "- first bullet",
            "  continued",
            "- second bullet",
            "",
            "1. step one",
            "2. step two",
            "",
            "Ctrl+O     Open a video",
            "Term  A description",
            "  that continues",
            "",
            "TIP: Helpful",
            "advice.",
            "",
            "NOTE: Careful.",
            "",
            "Example:",
            "  some/file_name.json   with comment");
        String html = HelpContentLoader.toHtmlBody(text);
        assertTrue(html.contains("<h1>PAGE TITLE</h1>"), html);
        assertTrue(html.contains("<h2>SECTION ONE</h2>"), html);
        assertTrue(html.contains("<p>A paragraph that continues here &amp; uses &lt;angle&gt; brackets.</p>"), html);
        assertTrue(html.contains("<ul>\n<li>first bullet continued</li>\n<li>second bullet</li>\n</ul>"), html);
        assertTrue(html.contains("<ol>\n<li>step one</li>\n<li>step two</li>\n</ol>"), html);
        assertTrue(html.contains("<tr><td class=\"key\">Ctrl+O</td><td>Open a video</td></tr>"), html);
        assertTrue(html.contains("<tr><td class=\"key\">Term</td><td>A description that continues</td></tr>"), html);
        assertTrue(html.contains("<div class=\"tip\"><b>Tip: </b>Helpful advice.</div>"), html);
        assertTrue(html.contains("<div class=\"note\"><b>Note: </b>Careful.</div>"), html);
        assertTrue(html.contains("<p>Example:</p>\n<pre>some/file_name.json   with comment</pre>"), html);
    }

    @Test
    void countsSearchMatchesIgnoringCaseAndLineBreaks() {
        assertEquals(2, HelpContentLoader.countMatches("Optical flow ... optical\nflow", "OPTICAL FLOW"));
        assertEquals(0, HelpContentLoader.countMatches("anything", "  "));
        assertEquals(0, HelpContentLoader.countMatches(null, "x"));
        assertEquals(3, HelpContentLoader.countMatches("aaa", "a"));
    }
}
