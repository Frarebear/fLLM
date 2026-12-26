//! Numbers, dates, times, amounts and units as spoken words (German and English), used by `textprep`.
//!
//! The scanner walks over the text once. At a digit it tries the longest reading first: date, clock time, amount of
//! money, range, fraction, ordinal, number with a unit, plain number. What it cannot read as a quantity (telephone
//! numbers, leading zeros, more than 15 digits) is spoken digit by digit, never dropped or replaced by a wrong value.

use super::textprep::Lang;

const DE_ONES: [&str; 20] = [
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn",
    "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn",
];
const DE_TENS: [&str; 10] = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"];
const EN_ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const EN_TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const DE_MONTHS: [&str; 12] = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"];
const EN_MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/// 1 to 999 as the front part of a longer German word ("ein", not "eins").
fn de_front(n: u64) -> String {
    let word = de_under_1000(n);
    if n % 100 == 1 { word[..word.len() - 1].to_string() } else { word }
}

fn de_under_1000(n: u64) -> String {
    match n {
        0..=19 => DE_ONES[n as usize].to_string(),
        20..=99 => match n % 10 {
            0 => DE_TENS[n as usize / 10].to_string(),
            r => format!("{}und{}", if r == 1 { "ein" } else { DE_ONES[r as usize] }, DE_TENS[n as usize / 10]),
        },
        _ => {
            let front = format!("{}hundert", if n / 100 == 1 { "ein" } else { DE_ONES[n as usize / 100] });
            if n % 100 == 0 { front } else { front + &de_under_1000(n % 100) }
        }
    }
}

/// German cardinal below 10^15.
pub fn german_number(n: u64) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (scale, one, many) in [(1_000_000_000_000, "Billion", "Billionen"), (1_000_000_000, "Milliarde", "Milliarden"), (1_000_000, "Million", "Millionen")] {
        match n / scale % 1000 {
            0 => {}
            1 => parts.push(format!("eine {one}")),
            count => parts.push(format!("{} {many}", de_under_1000(count))),
        }
    }
    let (thousands, rest) = (n / 1000 % 1000, n % 1000);
    let mut word = if thousands > 0 { de_front(thousands) + "tausend" } else { String::new() };
    if rest > 0 || n == 0 {
        word += &de_under_1000(rest);
    }
    if !word.is_empty() {
        parts.push(word);
    }
    parts.join(" ")
}

/// German ordinal in its shortest form ("dritte"); the caller adds "n" or "r".
pub fn german_ordinal(n: u64) -> String {
    let last = n % 100;
    let front = if n > last { german_number(n - last) } else { String::new() };
    match last {
        0 => front + "ste",
        1 => front + "erste",
        3 => front + "dritte",
        7 => front + "siebte",
        8 => front + "achte",
        2..=19 => format!("{front}{}te", DE_ONES[last as usize]),
        _ => format!("{front}{}ste", de_under_1000(last)),
    }
}

fn german_year(n: u64) -> String {
    if (1100..2000).contains(&n) {
        let rest = if n % 100 == 0 { String::new() } else { de_under_1000(n % 100) };
        return format!("{}hundert{rest}", de_under_1000(n / 100));
    }
    german_number(n)
}

fn en_under_1000(n: u64) -> String {
    match n {
        0..=19 => EN_ONES[n as usize].to_string(),
        20..=99 if n % 10 == 0 => EN_TENS[n as usize / 10].to_string(),
        20..=99 => format!("{}-{}", EN_TENS[n as usize / 10], EN_ONES[n as usize % 10]),
        _ if n % 100 == 0 => format!("{} hundred", EN_ONES[n as usize / 100]),
        _ => format!("{} hundred {}", EN_ONES[n as usize / 100], en_under_1000(n % 100)),
    }
}

/// English cardinal below 10^15.
pub fn english_number(n: u64) -> String {
    if n == 0 {
        return "zero".into();
    }
    let mut parts = Vec::new();
    for (scale, name) in [(1_000_000_000_000, " trillion"), (1_000_000_000, " billion"), (1_000_000, " million"), (1000, " thousand"), (1, "")] {
        let count = n / scale % 1000;
        if count > 0 {
            parts.push(en_under_1000(count) + name);
        }
    }
    parts.join(" ")
}

pub fn english_ordinal(n: u64) -> String {
    let word = english_number(n);
    let at = word.rfind([' ', '-']).map_or(0, |i| i + 1);
    let last = match &word[at..] {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        w => w.strip_suffix('y').map_or_else(|| format!("{w}th"), |stem| format!("{stem}ieth")),
    };
    format!("{}{last}", &word[..at])
}

fn english_year(n: u64) -> String {
    match n % 100 {
        _ if !(1100..2100).contains(&n) || (2000..2010).contains(&n) => english_number(n),
        0 => format!("{} hundred", english_number(n / 100)),
        r @ 1..=9 => format!("{} oh {}", english_number(n / 100), english_number(r)),
        r => format!("{} {}", english_number(n / 100), english_number(r)),
    }
}

/// Symbols behind a number: written form, German one / many / feminine, English one / many. The longest match wins.
type Unit = (&'static str, &'static str, &'static str, bool, &'static str, &'static str);
const UNITS: &[Unit] = &[
    ("km/h", "Kilometer pro Stunde", "Kilometer pro Stunde", false, "kilometer per hour", "kilometers per hour"),
    ("m/s", "Meter pro Sekunde", "Meter pro Sekunde", false, "meter per second", "meters per second"),
    ("km²", "Quadratkilometer", "Quadratkilometer", false, "square kilometer", "square kilometers"),
    ("m²", "Quadratmeter", "Quadratmeter", false, "square meter", "square meters"),
    ("cm²", "Quadratzentimeter", "Quadratzentimeter", false, "square centimeter", "square centimeters"),
    ("m³", "Kubikmeter", "Kubikmeter", false, "cubic meter", "cubic meters"),
    ("km", "Kilometer", "Kilometer", false, "kilometer", "kilometers"),
    ("cm", "Zentimeter", "Zentimeter", false, "centimeter", "centimeters"),
    ("mm", "Millimeter", "Millimeter", false, "millimeter", "millimeters"),
    ("m", "Meter", "Meter", false, "meter", "meters"),
    ("mg", "Milligramm", "Milligramm", false, "milligram", "milligrams"),
    ("kg", "Kilogramm", "Kilogramm", false, "kilogram", "kilograms"),
    ("g", "Gramm", "Gramm", false, "gram", "grams"),
    ("ml", "Milliliter", "Milliliter", false, "milliliter", "milliliters"),
    ("l", "Liter", "Liter", false, "liter", "liters"),
    ("L", "Liter", "Liter", false, "liter", "liters"),
    ("ms", "Millisekunde", "Millisekunden", true, "millisecond", "milliseconds"),
    ("s", "Sekunde", "Sekunden", true, "second", "seconds"),
    ("min", "Minute", "Minuten", true, "minute", "minutes"),
    ("h", "Stunde", "Stunden", true, "hour", "hours"),
    ("kWh", "Kilowattstunde", "Kilowattstunden", true, "kilowatt hour", "kilowatt hours"),
    ("kW", "Kilowatt", "Kilowatt", false, "kilowatt", "kilowatts"),
    ("MW", "Megawatt", "Megawatt", false, "megawatt", "megawatts"),
    ("W", "Watt", "Watt", false, "watt", "watts"),
    ("V", "Volt", "Volt", false, "volt", "volts"),
    ("Hz", "Hertz", "Hertz", false, "hertz", "hertz"),
    ("kHz", "Kilohertz", "Kilohertz", false, "kilohertz", "kilohertz"),
    ("MHz", "Megahertz", "Megahertz", false, "megahertz", "megahertz"),
    ("GHz", "Gigahertz", "Gigahertz", false, "gigahertz", "gigahertz"),
    ("KB", "Kilobyte", "Kilobyte", false, "kilobyte", "kilobytes"),
    ("kB", "Kilobyte", "Kilobyte", false, "kilobyte", "kilobytes"),
    ("MB", "Megabyte", "Megabyte", false, "megabyte", "megabytes"),
    ("GB", "Gigabyte", "Gigabyte", false, "gigabyte", "gigabytes"),
    ("TB", "Terabyte", "Terabyte", false, "terabyte", "terabytes"),
    ("°C", "Grad Celsius", "Grad Celsius", false, "degree Celsius", "degrees Celsius"),
    ("°F", "Grad Fahrenheit", "Grad Fahrenheit", false, "degree Fahrenheit", "degrees Fahrenheit"),
    ("°", "Grad", "Grad", false, "degree", "degrees"),
    ("%", "Prozent", "Prozent", false, "percent", "percent"),
    ("‰", "Promille", "Promille", false, "per mille", "per mille"),
];

/// Written form, German name and small coin, English one / many and small coin one / many.
type Money = (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str);
const MONEY: &[Money] = &[
    ("€", "Euro", "Cent", "euro", "euros", "cent", "cents"),
    ("EUR", "Euro", "Cent", "euro", "euros", "cent", "cents"),
    ("Euro", "Euro", "Cent", "euro", "euros", "cent", "cents"),
    ("euros", "Euro", "Cent", "euro", "euros", "cent", "cents"),
    ("US$", "US-Dollar", "Cent", "US dollar", "US dollars", "cent", "cents"),
    ("$", "Dollar", "Cent", "dollar", "dollars", "cent", "cents"),
    ("USD", "Dollar", "Cent", "dollar", "dollars", "cent", "cents"),
    ("Dollar", "Dollar", "Cent", "dollar", "dollars", "cent", "cents"),
    ("dollars", "Dollar", "Cent", "dollar", "dollars", "cent", "cents"),
    ("£", "Pfund", "Pence", "pound", "pounds", "penny", "pence"),
    ("CHF", "Franken", "Rappen", "franc", "francs", "centime", "centimes"),
];

#[derive(Clone)]
struct Num {
    int: String,
    frac: Option<String>,
    grouped: bool,
    end: usize,
}

impl Num {
    /// The value, when it is a quantity and not a row of digits.
    fn value(&self) -> Option<u64> {
        (self.int.len() <= 15 && (self.int.len() == 1 || !self.int.starts_with('0'))).then(|| self.int.parse().ok()).flatten()
    }
    fn is_one(&self) -> bool {
        self.int == "1" && self.frac.is_none()
    }
}

fn digit(c: &[char], i: usize) -> bool {
    c.get(i).is_some_and(char::is_ascii_digit)
}
fn letter(c: &[char], i: usize) -> bool {
    c.get(i).is_some_and(|c| c.is_alphabetic())
}
fn blank(c: &[char], i: usize) -> bool {
    matches!(c.get(i), Some(' ' | '\u{a0}' | '\u{202f}'))
}
fn dash(c: &[char], i: usize) -> bool {
    matches!(c.get(i), Some('-' | '–'))
}
fn run(c: &[char], i: usize) -> String {
    c[i.min(c.len())..].iter().take_while(|c| c.is_ascii_digit()).collect()
}
/// `text` stands at `i`, and no letter or digit follows when it ends in a letter.
fn stands(c: &[char], i: usize, text: &str) -> Option<usize> {
    let mut j = i;
    for t in text.chars() {
        if c.get(j) != Some(&t) {
            return None;
        }
        j += 1;
    }
    let open = text.chars().next_back().is_some_and(char::is_alphabetic) && c.get(j).is_some_and(|c| c.is_alphanumeric() || matches!(c, '²' | '³'));
    (!open).then_some(j)
}
fn word_at(c: &[char], i: usize) -> String {
    c[i.min(c.len())..].iter().take_while(|c| c.is_alphabetic()).collect()
}
/// The word that ends before `i` (blanks between), and where it starts.
fn word_before(c: &[char], i: usize) -> (String, usize) {
    let mut end = i;
    while end > 0 && blank(c, end - 1) {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && c[start - 1].is_alphabetic() {
        start -= 1;
    }
    (c[start..end].iter().collect(), start)
}

fn scan(c: &[char], i: usize, lang: Lang) -> Num {
    let (group, point) = if lang == Lang::German { ('.', ',') } else { (',', '.') };
    let mut int = run(c, i);
    let mut end = i + int.len();
    let mut grouped = false;
    if int.len() <= 3 && !int.starts_with('0') {
        let groups = |sep: &dyn Fn(char) -> bool| {
            let mut j = end;
            while c.get(j).is_some_and(|&s| sep(s)) && run(c, j + 1).len() == 3 {
                j += 4;
            }
            j
        };
        let mut j = groups(&|s| s == group || matches!(s, '\u{a0}' | '\u{202f}'));
        if j == end {
            j = groups(&|s| s == ' ');
            if j < end + 8 {
                j = end; // "Raum 5 100" is two numbers, "1 234 567" is one
            }
        }
        if j > end {
            int.extend(c[end..j].iter().filter(|c| c.is_ascii_digit()));
            (end, grouped) = (j, true);
        }
    }
    let mut frac = None;
    if c.get(end) == Some(&point) && digit(c, end + 1) {
        let digits = run(c, end + 1);
        let after = end + 1 + digits.len();
        // "1,2,3" is a list and "3.5.1" a version, no decimal number
        if !(matches!(c.get(after), Some('.' | ',')) && digit(c, after + 1)) {
            (frac, end) = (Some(digits), after);
        }
    }
    Num { int, frac, grouped, end }
}

fn digits_spoken(digits: &str, lang: Lang) -> String {
    let words = if lang == Lang::German { &DE_ONES } else { &EN_ONES };
    digits.bytes().map(|d| words[usize::from(d - b'0')]).collect::<Vec<_>>().join(" ")
}

fn cardinal(n: u64, lang: Lang) -> String {
    if lang == Lang::German { german_number(n) } else { english_number(n) }
}

fn spoken(n: &Num, lang: Lang) -> String {
    let front = n.value().map_or_else(|| digits_spoken(&n.int, lang), |v| cardinal(v, lang));
    match &n.frac {
        Some(f) => format!("{front} {} {}", if lang == Lang::German { "Komma" } else { "point" }, digits_spoken(f, lang)),
        None => front,
    }
}

/// The number before a noun: "ein Euro", "eine Stunde", "zwei Stunden".
fn counted(n: &Num, feminine: bool, lang: Lang) -> String {
    match lang {
        Lang::German if n.is_one() => if feminine { "eine" } else { "ein" }.into(),
        _ => spoken(n, lang),
    }
}

/// A guess at the gender of a German noun from its ending.
fn feminine(noun: &str) -> bool {
    const NOT: [&str; 14] = ["Name", "Ende", "Kunde", "Junge", "Buchstabe", "Gemüse", "Auge", "Interesse", "Gebäude", "Kollege", "Experte", "Hase", "Löwe", "Gedanke"];
    const TOO: [&str; 8] = ["Million", "Person", "Zahl", "Nacht", "Stadt", "Bank", "Frau", "Antwort"];
    TOO.contains(&noun) || !NOT.contains(&noun) && ["e", "ung", "heit", "keit", "ion", "tät", "schaft"].iter().any(|end| noun.ends_with(end))
}

fn month(word: &str, lang: Lang) -> bool {
    if lang == Lang::German { DE_MONTHS.contains(&word) || word == "Jänner" } else { EN_MONTHS.contains(&word) }
}

/// Words before a German ordinal that ask for the ending "n".
const DE_N: &[&str] = &[
    "am", "vom", "zum", "zur", "im", "beim", "ins", "dem", "den", "des", "einem", "einen", "einer", "jeden", "jedem", "diesem", "diesen", "seinem", "seinen",
    "seiner", "ihrem", "ihren", "ihrer", "meinem", "meinen", "meiner", "unserem", "unseren", "unserer", "bis", "seit", "ab", "nach", "vor", "mit",
];
const DE_ARTICLES: &[&str] = &["der", "die", "das", "ein", "eine", "jede", "jeder", "jedes", "diese", "dieser", "dieses", "sein", "seine", "ihr", "ihre", "mein", "meine", "unser", "unsere"];
const DE_PREPOSITIONS: &[&str] = &["in", "an", "auf", "aus", "bei", "mit", "nach", "von", "vor", "seit", "zu", "ab", "unter", "über", "während", "wegen", "trotz", "neben", "hinter"];

struct Scanner<'a> {
    c: &'a [char],
    lang: Lang,
    out: String,
    /// Ending of the last German ordinal: "am 3., 4. und 5. Mai".
    ending: Option<&'static str>,
    /// End of a row that was spoken digit by digit: the next group belongs to it ("0171 123456").
    digits_until: usize,
}

/// Expands every number, date, time, amount and unit in `text`.
pub fn expand(text: &str, lang: Lang) -> String {
    if lang == Lang::Other {
        return text.to_string();
    }
    let c: Vec<char> = text.chars().collect();
    let mut s = Scanner { c: &c, lang, out: String::with_capacity(text.len()), ending: None, digits_until: usize::MAX };
    let mut i = 0;
    while i < c.len() {
        match s.at(i) {
            Some((words, end)) => {
                // "MP3" and "5G": a space between letters and the number word
                if s.out.chars().next_back().is_some_and(char::is_alphanumeric) {
                    s.out.push(' ');
                }
                s.out += &words;
                if letter(&c, end) && !words.ends_with([' ', '-']) && !words.is_empty() {
                    s.out.push(' ');
                }
                i = end;
            }
            None => {
                if matches!(c[i], '.' | '!' | '?' | '\n') {
                    s.ending = None;
                }
                s.out.push(c[i]);
                i += 1;
            }
        }
    }
    s.out
}

impl Scanner<'_> {
    fn de(&self) -> bool {
        self.lang == Lang::German
    }
    fn to(&self) -> &'static str {
        if self.de() { " bis " } else { " to " }
    }

    /// What starts at `i`, in words, and where it ends.
    fn at(&mut self, i: usize) -> Option<(String, usize)> {
        let (c, lang) = (self.c, self.lang);
        if !digit(c, i) {
            // a currency sign in front, or a sign
            for m in MONEY {
                if let Some(j) = stands(c, i, m.0).map(|j| j + usize::from(blank(c, j))) {
                    let free = !m.0.starts_with(char::is_alphabetic) || i == 0 || !c[i - 1].is_alphanumeric();
                    if free && digit(c, j) && !m.0.ends_with("uro") && !m.0.ends_with("ollar") && !m.0.ends_with('s') {
                        let n = scan(c, j, lang);
                        return Some(self.money(&n, m, n.end));
                    }
                }
            }
            let free = i == 0 || matches!(c[i - 1], ' ' | '\u{a0}' | '\n' | '\t' | '(' | '[' | '"' | '„' | '“');
            if free && digit(c, i + 1) {
                match c[i] {
                    '-' | '−' | '–' => return self.at(i + 1).map(|(words, end)| (format!("minus {words}"), end)),
                    '+' => {
                        let row = run(c, i + 1);
                        self.digits_until = i + 1 + row.len();
                        return Some((format!("plus {}", digits_spoken(&row, lang)), self.digits_until));
                    }
                    _ => {}
                }
            }
            return None;
        }
        self.date(i).or_else(|| self.time(i)).or_else(|| self.row(i)).or_else(|| self.quantity(i))
    }

    /// Ending of a German ordinal at `i`, from the words around it.
    fn ordinal_ending(&self, i: usize, noun: &str) -> &'static str {
        let (before, start) = word_before(self.c, i);
        let before = before.to_lowercase();
        let joined = matches!(before.as_str(), "und" | "oder" | "bis" | "sowie") || (before.is_empty() && start > 0);
        if let (true, Some(ending)) = (joined, self.ending) {
            return ending;
        }
        match before.as_str() {
            b if DE_N.contains(&b) => "n",
            "der" | "dieser" if DE_PREPOSITIONS.contains(&word_before(self.c, start).0.to_lowercase().as_str()) => "n",
            "ein" | "sein" | "ihr" | "mein" | "unser" | "jeder" | "dieser" => "r",
            b if DE_ARTICLES.contains(&b) => "",
            _ if feminine(noun) => "",
            _ => "r",
        }
    }

    fn ordinal(&mut self, i: usize, n: u64, noun: &str) -> String {
        let ending = self.ordinal_ending(i, noun);
        self.ending = Some(ending);
        german_ordinal(n) + ending
    }

    fn date(&mut self, i: usize) -> Option<(String, usize)> {
        let c = self.c;
        let part = |i: usize, max: u64| {
            let r = run(c, i);
            let v = r.parse::<u64>().ok().filter(|v| r.len() <= 2 && (1..=max).contains(v))?;
            Some((v, i + r.len()))
        };
        // 2024-03-12
        let year = run(c, i);
        if year.len() == 4 && c.get(i + 4) == Some(&'-') {
            if let Some((m, e)) = part(i + 5, 12).filter(|&(_, e)| e == i + 7 && c.get(e) == Some(&'-')) {
                if let Some((d, e)) = part(e + 1, 31).filter(|&(_, e)| e == i + 10 && !digit(c, e)) {
                    let y = year.parse().ok()?;
                    return Some((
                        if self.de() {
                            format!("{} {} {}", self.ordinal(i, d, ""), DE_MONTHS[m as usize - 1], german_year(y))
                        } else {
                            format!("{} {}, {}", EN_MONTHS[m as usize - 1], english_ordinal(d), english_year(y))
                        },
                        e,
                    ));
                }
            }
        }
        if !self.de() {
            // "3 March" and "March 3, 2024"
            let (d, e) = part(i, 31)?;
            if month(&word_before(c, i).0, self.lang) && !(matches!(c.get(e), Some(':' | '.' | ',' | '/')) && digit(c, e + 1)) && !letter(c, e) {
                let mut words = english_ordinal(d);
                let y = if c.get(e) == Some(&',') { e + 2 } else { e + 1 };
                let year = run(c, y);
                if year.len() == 4 && blank(c, y - 1) {
                    words += &format!("{} {}", if y == e + 2 { "," } else { "" }, english_year(year.parse().ok()?));
                    return Some((words, y + 4));
                }
                return Some((words, e));
            }
            if blank(c, e) && month(&word_at(c, e + 1), self.lang) {
                let the = if word_before(c, i).0.eq_ignore_ascii_case("the") { "" } else { "the " };
                return Some((format!("{the}{} of", english_ordinal(d)), e));
            }
            return None;
        }
        // 12.03.2024, 12. 3. 2024, am 12.3.
        let (d, e) = part(i, 31).filter(|&(_, e)| c.get(e) == Some(&'.'))?;
        let e = e + 1 + usize::from(blank(c, e + 1));
        let (m, e) = part(e, 12).filter(|&(_, e)| c.get(e) == Some(&'.'))?;
        let y = e + 1 + usize::from(blank(c, e + 1));
        let year = run(c, y);
        let before = word_before(c, i).0.to_lowercase();
        let name = DE_MONTHS[m as usize - 1];
        if year.len() == 4 || (year.len() == 2 && y == e + 1 && !matches!(c.get(y + 2), Some('.' | ':'))) {
            let v: u64 = year.parse().ok()?;
            let v = if year.len() == 4 { v } else if v < 70 { 2000 + v } else { 1900 + v };
            return Some((format!("{} {name} {}", self.ordinal(i, d, ""), german_year(v)), y + year.len()));
        }
        if !digit(c, e + 1) && ["am", "vom", "zum", "bis", "seit", "ab", "dem", "den"].contains(&before.as_str()) {
            // the full stop may end the sentence as well
            let end = if c.get(e + 1).is_none_or(|c| *c == '\n') { e } else { e + 1 };
            return Some((format!("{} {name}", self.ordinal(i, d, "")), end));
        }
        None
    }

    fn time(&mut self, i: usize) -> Option<(String, usize)> {
        let (c, lang) = (self.c, self.lang);
        let hour = run(c, i);
        let mut e = i + hour.len();
        let h: u64 = hour.parse().ok().filter(|_| hour.len() <= 2)?;
        let clock = |e: usize| if blank(c, e) { stands(c, e + 1, "Uhr") } else { stands(c, e, "Uhr") };
        let colon = c.get(e) == Some(&':');
        let minutes = run(c, e + 1);
        let valid = h <= 24 && minutes.len() == 2 && minutes.as_str() < "60";
        if colon && digit(c, e + 1) && !valid {
            // a result or a ratio: 3:2, 16:9
            let n = scan(c, e + 1, lang);
            return Some((format!("{}{}{}", cardinal(h, lang), if self.de() { " zu " } else { " to " }, spoken(&n, lang)), n.end));
        }
        if !valid || !(colon || (self.de() && c.get(e) == Some(&'.') && clock(e + 3).is_some())) {
            return None;
        }
        e += 3;
        let m: u64 = minutes.parse().ok()?;
        let seconds = run(c, e + 1);
        let seconds = (c.get(e) == Some(&':') && seconds.len() == 2).then(|| seconds.parse::<u64>().ok()).flatten();
        if seconds.is_some() {
            e += 3;
        }
        let mut words;
        if self.de() {
            words = format!("{} Uhr", if h == 1 { "ein".into() } else { german_number(h) });
            if m > 0 {
                words += &format!(" {}", german_number(m));
            }
            match seconds {
                Some(1) => words += " und eine Sekunde",
                Some(s) if s > 0 => words += &format!(" und {} Sekunden", german_number(s)),
                _ => {}
            }
            e = clock(e).unwrap_or(e);
        } else {
            words = english_number(h);
            let half = e + usize::from(blank(c, e));
            let half = ["am", "AM", "a.m.", "pm", "PM", "p.m."].iter().find_map(|t| stands(c, half, t).map(|end| (t, end)));
            match m {
                0 if half.is_none() => words += " o'clock",
                0 => {}
                1..=9 => words += &format!(" oh {}", english_number(m)),
                _ => words += &format!(" {}", english_number(m)),
            }
            if let Some(s) = seconds.filter(|s| *s > 0) {
                words += &format!(" and {} second{}", english_number(s), if s == 1 { "" } else { "s" });
            }
            if let Some((t, end)) = half {
                words += if t.starts_with(['a', 'A']) { " AM" } else { " PM" };
                // the last dot of "p.m." may end the sentence as well
                e = if t.ends_with('.') && c.get(end).is_none_or(|c| *c == '\n') { end - 1 } else { end };
            }
        }
        if dash(c, e) && digit(c, e + 1) {
            words += self.to();
            e += 1;
        }
        Some((words, e))
    }

    /// Telephone numbers and other rows of digits.
    fn row(&mut self, i: usize) -> Option<(String, usize)> {
        let c = self.c;
        let first = run(c, i);
        let goes_on = self.digits_until != usize::MAX && i > 0 && i == self.digits_until + 1 && matches!(c[i - 1], ' ' | '/' | '-');
        let mut parts = vec![first.clone()];
        let mut e = i + first.len();
        while c.get(e) == Some(&'-') && digit(c, e + 1) {
            let part = run(c, e + 1);
            e += 1 + part.len();
            parts.push(part);
        }
        let hyphens = parts.len() > 2 && parts.iter().map(String::len).sum::<usize>() >= 7;
        if !hyphens {
            e = i + first.len();
            let zero = first.len() > 1 && first.starts_with('0') && !matches!(c.get(e), Some(',' | '.') if digit(c, e + 1));
            if !(goes_on || zero || first.len() > 15) {
                return None;
            }
            parts.truncate(1);
        }
        self.digits_until = e;
        Some((parts.iter().map(|p| digits_spoken(p, self.lang)).collect::<Vec<_>>().join(", "), e))
    }

    fn quantity(&mut self, i: usize) -> Option<(String, usize)> {
        let (c, lang) = (self.c, self.lang);
        let n = scan(c, i, lang);
        let e = n.end;
        let whole = n.frac.is_none() && !n.grouped;
        // 1/2, 24/7
        if whole && c.get(e) == Some(&'/') && digit(c, e + 1) {
            let d = scan(c, e + 1, lang);
            if let (Some(a), Some(b), true) = (n.value(), d.value(), d.frac.is_none() && c.get(d.end) != Some(&'/')) {
                if a > 0 && a < b && b <= 20 {
                    return Some((self.fraction(a, b), d.end));
                }
            }
            return Some((spoken(&n, lang) + " ", e + 1));
        }
        if whole && self.de() {
            if let Some(found) = self.german_dot(i, &n) {
                return Some(found);
            }
        }
        if whole && !self.de() {
            if let Some(found) = self.english_suffix(&n) {
                return Some(found);
            }
        }
        // 10-12, 2020 – 2024
        let second = if dash(c, e) && digit(c, e + 1) {
            Some(e + 1)
        } else if blank(c, e) && c.get(e + 1) == Some(&'–') && blank(c, e + 2) && digit(c, e + 3) {
            Some(e + 3)
        } else {
            None
        };
        if let Some(j) = second {
            let m = scan(c, j, lang);
            let first = if self.is_year(i, &n, m.end) { self.year(&n) } else { spoken(&n, lang) };
            let (rest, end) = if first == spoken(&n, lang) || !whole { self.plain(j, &m) } else { (self.year(&m), m.end) };
            return Some((format!("{first}{}{rest}", self.to()), end));
        }
        // 3x, 3-mal, 16-jährig, 90er
        if self.de() && whole {
            if let Some(end) = stands(c, e, "x").or_else(|| stands(c, e, "×")) {
                return Some((counted(&n, false, lang) + "mal", end));
            }
            let glued = c.get(e) == Some(&'-') && c.get(e + 1).is_some_and(|c| c.is_lowercase());
            if glued || stands(c, e, "er").is_some() || stands(c, e, "fach").is_some() {
                let word = if self.is_year(i, &n, e) { self.year(&n) } else { counted(&n, false, lang) };
                let from = e + usize::from(glued);
                let tail = word_at(c, from);
                return Some((word + &tail, from + tail.chars().count()));
            }
        }
        // a version or a list: 3.5.1, 1,2,3
        if matches!(c.get(e), Some('.' | ',')) && digit(c, e + 1) {
            let between = match (c[e], self.de()) {
                ('.', true) => " Punkt ",
                ('.', false) => " point ",
                _ => ", ",
            };
            return Some((spoken(&n, lang) + between, e + 1));
        }
        Some(self.plain(i, &n))
    }

    /// A number with the unit, amount or noun behind it.
    fn plain(&mut self, i: usize, n: &Num) -> (String, usize) {
        let (c, lang) = (self.c, self.lang);
        let e = n.end;
        let next = e + usize::from(blank(c, e));
        // "4,- €"
        let coins = if stands(c, e, ",-").or_else(|| stands(c, e, ",–")).is_some() { e + 2 } else { e };
        let after = coins + usize::from(blank(c, coins));
        if let Some((m, end)) = MONEY.iter().filter_map(|m| stands(c, after, m.0).map(|end| (m, end))).max_by_key(|(_, end)| *end) {
            return self.money(n, m, end);
        }
        if let Some((u, end)) = UNITS.iter().filter_map(|u| stands(c, next, u.0).map(|end| (u, end))).max_by_key(|(_, end)| *end) {
            // "um 5 h" and "5 s" are units, "Plan 5 s" does not occur; a letter glued to a full stop is an abbreviation
            let (name, words) = match (self.de(), n.is_one()) {
                (true, true) => (u.1, counted(n, u.3, lang)),
                (true, false) => (u.2, spoken(n, lang)),
                (false, true) => (u.4, spoken(n, lang)),
                (false, false) => (u.5, spoken(n, lang)),
            };
            return (format!("{words} {name}"), end);
        }
        let noun = if blank(c, e) { word_at(c, e + 1) } else { String::new() };
        if self.de() && n.is_one() {
            let (before, _) = word_before(c, i);
            let counts = noun.chars().next().is_some_and(char::is_uppercase) && !before.chars().next().is_some_and(|b| b.is_uppercase() && i > before.chars().count() + 1);
            if noun == "Millionen" || noun == "Milliarden" {
                return (format!("eine {}", if noun == "Millionen" { "Million" } else { "Milliarde" }), e + 1 + noun.chars().count());
            }
            if counts {
                return (if feminine(&noun) { "eine" } else { "ein" }.into(), e);
            }
        }
        if self.is_year(i, n, e) {
            return (self.year(n), e);
        }
        (spoken(n, lang), e)
    }

    fn year(&self, n: &Num) -> String {
        match (n.value().filter(|_| n.int.len() == 4), self.de()) {
            (Some(v), true) => german_year(v),
            (Some(v), false) => english_year(v),
            _ => spoken(n, self.lang),
        }
    }

    /// Four digits without a separator that name a year.
    fn is_year(&self, i: usize, n: &Num, e: usize) -> bool {
        let Some(v) = n.value().filter(|_| n.int.len() == 4 && n.frac.is_none() && !n.grouped) else { return false };
        if self.de() {
            return (1100..2000).contains(&v);
        }
        const BEFORE: [&str; 14] = ["in", "since", "by", "from", "until", "till", "year", "before", "after", "around", "during", "to", "circa", "summer"];
        let before = word_before(self.c, i).0;
        let noun = blank(self.c, e) && letter(self.c, e + 1) && word_at(self.c, e + 1).ends_with('s');
        (1100..2100).contains(&v) && (BEFORE.contains(&before.to_lowercase().as_str()) || month(&before, self.lang) || (1900..2100).contains(&v) && !noun)
    }

    fn money(&self, n: &Num, m: &Money, end: usize) -> (String, usize) {
        let (c, de) = (self.c, self.de());
        // "$2.5 million", "2,5 Millionen €" has the word in front of the sign and is read in order
        let scale = if blank(c, end) { word_at(c, end + 1) } else { String::new() };
        if ["million", "billion", "trillion", "thousand", "Million", "Millionen", "Milliarde", "Milliarden", "Billionen"].contains(&scale.as_str()) {
            let name = if de { m.1 } else { m.4 };
            return (format!("{} {scale} {name}", counted(n, true, self.lang)), end + 1 + scale.chars().count());
        }
        let coins = n.frac.as_deref().filter(|f| f.len() == 2).and_then(|f| f.parse::<u64>().ok());
        let whole = Num { frac: None, ..n.clone() };
        let one = whole.is_one();
        let big = format!("{} {}", counted(&whole, false, self.lang), if de { m.1 } else if one { m.3 } else { m.4 });
        let small = |v: u64| {
            let word = if de && v == 1 { "ein".into() } else { cardinal(v, self.lang) };
            format!("{word} {}", if de { m.2 } else if v == 1 { m.5 } else { m.6 })
        };
        let words = match (coins, &n.frac) {
            (None, Some(_)) => format!("{} {}", spoken(n, self.lang), if de { m.1 } else { m.4 }),
            (None, None) | (Some(0), _) => big,
            (Some(v), _) if n.int == "0" => small(v),
            (Some(v), _) if de => format!("{big} {}", german_number(v)),
            (Some(v), _) => format!("{big} and {}", small(v)),
        };
        (words, end)
    }

    fn fraction(&self, a: u64, b: u64) -> String {
        if self.de() {
            let front = if a == 1 { "ein".into() } else { german_number(a) };
            let part = match b {
                2 => return format!("{front} halb"),
                _ => german_ordinal(b).trim_end_matches("te").to_string() + "tel",
            };
            let mut part = part.chars();
            let first = part.next().map(|c| c.to_uppercase().to_string()).unwrap_or_default();
            return format!("{front} {first}{}", part.as_str());
        }
        let part = match b {
            2 => "half".into(),
            4 => "quarter".into(),
            _ => english_ordinal(b),
        };
        format!("{} {part}{}", english_number(a), if a == 1 { "" } else { "s" })
    }

    /// "3." as an ordinal: "am 3. Mai", "im 2. Stock", "3.-5. Mai". A full stop that only ends a sentence is left alone.
    fn german_dot(&mut self, i: usize, n: &Num) -> Option<(String, usize)> {
        let (c, e) = (self.c, n.end);
        let v = n.value().filter(|_| n.int.len() <= 3 && c.get(e) == Some(&'.'))?;
        if v == 0 {
            return None;
        }
        if dash(c, e + 1) && digit(c, e + 2) {
            return Some((self.ordinal(i, v, "") + " bis ", e + 2));
        }
        let before = word_before(c, i).0.to_lowercase();
        let joined = self.ending.is_some() && (matches!(before.as_str(), "und" | "oder" | "bis" | "sowie") || before.is_empty());
        let article = DE_ARTICLES.contains(&before.as_str()) || DE_N.contains(&before.as_str()) && !["bis", "seit", "ab", "nach", "vor", "mit"].contains(&before.as_str());
        let after = if blank(c, e + 1) { word_at(c, e + 2) } else { String::new() };
        if month(&after, self.lang) || !after.is_empty() && (joined || article || after.chars().next().is_some_and(char::is_lowercase)) {
            return Some((self.ordinal(i, v, &after), e + 1));
        }
        if c.get(e + 1) == Some(&',') && (article || joined) {
            return Some((self.ordinal(i, v, ""), e + 1));
        }
        if c.get(e + 1).is_none_or(|c| *c == '\n') && ["am", "vom", "zum"].contains(&before.as_str()) {
            return Some((self.ordinal(i, v, ""), e));
        }
        None
    }

    /// 1st, 1990s, 80s, 3x.
    fn english_suffix(&self, n: &Num) -> Option<(String, usize)> {
        let (c, e, v) = (self.c, n.end, n.value()?);
        if let Some(end) = ["st", "nd", "rd", "th"].iter().find_map(|s| stands(c, e, s)) {
            return Some((english_ordinal(v), end));
        }
        if let Some(end) = stands(c, e, "x").or_else(|| stands(c, e, "×")) {
            return Some((format!("{} times", english_number(v)), end));
        }
        let end = stands(c, e, "s").filter(|_| v % 10 == 0 && (20..100).contains(&v) || v % 10 == 0 && (1100..2100).contains(&v))?;
        let word = if v < 100 { english_number(v) } else { english_year(v) };
        Some((word.strip_suffix('y').map_or_else(|| format!("{word}s"), |stem| format!("{stem}ies")), end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_words() {
        for (n, de, en) in [
            (0, "null", "zero"),
            (1, "eins", "one"),
            (21, "einundzwanzig", "twenty-one"),
            (101, "einhunderteins", "one hundred one"),
            (1234, "eintausendzweihundertvierunddreißig", "one thousand two hundred thirty-four"),
            (21_000, "einundzwanzigtausend", "twenty-one thousand"),
            (101_001, "einhunderteintausendeins", "one hundred one thousand one"),
            (1_000_000, "eine Million", "one million"),
            (2_000_000_017, "zwei Milliarden siebzehn", "two billion seventeen"),
        ] {
            assert_eq!(german_number(n), de);
            assert_eq!(english_number(n), en);
        }
        for (n, de, en) in [(1, "erste", "first"), (3, "dritte", "third"), (7, "siebte", "seventh"), (12, "zwölfte", "twelfth"), (20, "zwanzigste", "twentieth"), (21, "einundzwanzigste", "twenty-first"), (100, "einhundertste", "one hundredth"), (103, "einhundertdritte", "one hundred third")] {
            assert_eq!(german_ordinal(n), de);
            assert_eq!(english_ordinal(n), en);
        }
    }

    #[test]
    fn german_text() {
        for (text, want) in [
            ("Es ist 14:30 Uhr.", "Es ist vierzehn Uhr dreißig."),
            ("Um 14.30 Uhr oder 1:05 Uhr, spätestens 18 Uhr.", "Um vierzehn Uhr dreißig oder ein Uhr fünf, spätestens achtzehn Uhr."),
            ("Offen 9:00-17:30 Uhr", "Offen neun Uhr bis siebzehn Uhr dreißig"),
            ("Das kostet 3,50 € oder 3,50 Euro.", "Das kostet drei Euro fünfzig oder drei Euro fünfzig."),
            ("1 €, 0,99 €, 5,00 €, 1.299 EUR, 4,- €", "ein Euro, neunundneunzig Cent, fünf Euro, eintausendzweihundertneunundneunzig Euro, vier Euro"),
            ("2,5 Millionen Euro", "zwei Komma fünf Millionen Euro"),
            ("Am 3. März und am 24. Dezember.", "Am dritten März und am vierundzwanzigsten Dezember."),
            ("Der 3. März, der 1. Mai", "Der dritte März, der erste Mai"),
            ("Am 3., 4. und 5. Mai", "Am dritten, vierten und fünften Mai"),
            ("Vom 3.-5. Mai", "Vom dritten bis fünften Mai"),
            ("3. Oktober", "dritter Oktober"),
            ("Im 2. Stock, in der 3. Klasse, die 2. Runde", "Im zweiten Stock, in der dritten Klasse, die zweite Runde"),
            ("Er ist 3. Dann kam Anna.", "Er ist drei. Dann kam Anna."),
            ("Am 12.03.2024 und am 5.6.", "Am zwölften März zweitausendvierundzwanzig und am fünften Juni."),
            ("Geboren 1984, seit 2020", "Geboren neunzehnhundertvierundachtzig, seit zweitausendzwanzig"),
            ("2020-2024 oder 10–12 kg", "zweitausendzwanzig bis zweitausendvierundzwanzig oder zehn bis zwölf Kilogramm"),
            ("50 km/h, 1 h, 1 km, 25 °C, 50%, 80 m²", "fünfzig Kilometer pro Stunde, eine Stunde, ein Kilometer, fünfundzwanzig Grad Celsius, fünfzig Prozent, achtzig Quadratmeter"),
            ("-5 °C und 0,5 %", "minus fünf Grad Celsius und null Komma fünf Prozent"),
            ("3/4 oder 1/2 oder 1/3", "drei Viertel oder ein halb oder ein Drittel"),
            ("1 Apfel, 1 Frage, Kapitel 1", "ein Apfel, eine Frage, Kapitel eins"),
            ("Das Spiel endete 3:2.", "Das Spiel endete drei zu zwei."),
            ("Ruf 0171 1234567 an.", "Ruf null eins sieben eins eins zwei drei vier fünf sechs sieben an."),
            ("Version 3.5.1", "Version drei Punkt fünf Punkt eins"),
            ("Er kam 3x, der 16-jährige aus den 90er Jahren.", "Er kam dreimal, der sechzehnjährige aus den neunziger Jahren."),
            ("MP3 und 5G", "MP drei und fünf G"),
            ("1.234.567 Stück", "eine Million zweihundertvierunddreißigtausendfünfhundertsiebenundsechzig Stück"),
            ("99999999999999999999", "neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun"),
        ] {
            assert_eq!(expand(text, Lang::German), want);
        }
    }

    #[test]
    fn english_text() {
        for (text, want) in [
            ("It costs $5.99 or $1 or $2.5 million.", "It costs five dollars and ninety-nine cents or one dollar or two point five million dollars."),
            ("At 2:05 pm, 9:00 or 9:30 a.m.", "At two oh five PM, nine o'clock or nine thirty AM."),
            ("On March 3, 2024 and on 4 July", "On March third, twenty twenty-four and on the fourth of July"),
            ("In 1984, 2005 and 1,234 people", "In nineteen eighty-four, two thousand five and one thousand two hundred thirty-four people"),
            ("the 1st prize, the 22nd, the 1990s", "the first prize, the twenty-second, the nineteen nineties"),
            ("3.5 km, 1 km, 60%", "three point five kilometers, one kilometer, sixty percent"),
            ("3/4 or 1/2", "three quarters or one half"),
            ("10-12 days", "ten to twelve days"),
            ("Call 555-123-4567.", "Call five five five, one two three, four five six seven."),
            ("a 5-year-old", "a five-year-old"),
            ("2024-03-12", "March twelfth, twenty twenty-four"),
        ] {
            assert_eq!(expand(text, Lang::English), want);
        }
    }

    #[test]
    fn other_languages_keep_their_digits() {
        assert_eq!(expand("Il est 14:30.", Lang::Other), "Il est 14:30.");
    }
}
