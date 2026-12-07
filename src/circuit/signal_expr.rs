//! Computed signals: arithmetic expressions over sampled signals of one time base, e.g.
//! `V(out) - V(out_n)`, `V(out) / I(V_1)` or `I(V_1) * 10`, plus window statistics (mean,
//! RMS, min, max) of a sampled signal.
//!
//! Pure post-processing like the rest of [`super::waveform`]: it reads samples and models no
//! physical quantity. Every interface (plot, AI tools, FFI) uses this single implementation.
//!
//! # Expression language
//!
//! - Numbers: `12`, `0.5`, `1.5e-3`, with an optional SI prefix directly after the number:
//!   `f p n u µ m k M G T` (`10k` = 10 000, `2m` = 0.002). The decimal separator is `.`.
//! - Signals: their display name, e.g. `V(out)`, `I(V_1)`, `i(t)`. A name is matched exactly
//!   first, then without regard to case if that is unique. Spaces inside the brackets are
//!   ignored (`V( out )`).
//! - `t` (or `time`): the time in s; `pi`: π.
//! - Operators: `+ - * / ^` (power, right-associative), unary `-` and `+`, brackets. `-2^2`
//!   is −4.
//! - Functions: `abs sqrt exp ln log10 sin cos tan atan sign` (element-wise), `min(a, b)`,
//!   `max(a, b)`, `pow(a, b)`, and over the whole time range: `deriv(x)` (dx/dt, central
//!   differences), `integ(x)` (cumulative trapezoidal ∫x dt from the first time point),
//!   `avg(x)` and `rms(x)` (time-weighted mean and RMS of the linear interpolation, as a
//!   constant). Arguments are separated by `,` or `;`.
//!
//! # Units
//!
//! The unit of the result is derived from the units of the signals (`V`, `A`, `W`, `J`, `s`
//! and the other SI units of [`Unit::parse`]): `*` and `/` combine units, `deriv` divides by
//! s, `integ` multiplies by s. Numbers carry no unit, so `I(V_1) * 10` stays in A. Adding
//! values of different units, or a function such as `sin` of a value with a unit, gives an
//! unknown unit (`?`) instead of an error: a number can stand for a quantity with a unit
//! (`10` Ω in `V(a) + 10 * I(L)`), which the expression cannot know.

use crate::{Error, Result};

/// One sampled input signal of [`evaluate`]: its display name, SI unit and samples (one per
/// time point of the shared time base).
#[derive(Debug, Clone, Copy)]
pub struct SignalRef<'a> {
    /// Display name used in expressions, e.g. `V(out)`.
    pub name: &'a str,
    /// SI unit symbol, e.g. `V`, `A`, `W`, `J` (see [`Unit::parse`]); unknown symbols give an
    /// unknown unit.
    pub unit: &'a str,
    /// Samples, unit [`Self::unit`], same length as the time base.
    pub y: &'a [f64],
}

/// Physical dimension as exponents of V, A and s (enough for every electrical SI unit:
/// W = V·A, J = V·A·s, Ω = V/A, H = V·s/A, F = A·s/V, …), or unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// `V^v · A^a · s^s`; all zero is dimensionless.
    Known { v: i32, a: i32, s: i32 },
    /// Not derivable (e.g. a sum of a voltage and a current).
    Unknown,
}

/// Named units and their exponents (V, A, s), in the order they are preferred for display.
const NAMED: &[(&str, (i32, i32, i32))] = &[
    ("V", (1, 0, 0)),
    ("A", (0, 1, 0)),
    ("W", (1, 1, 0)),
    ("J", (1, 1, 1)),
    ("Ω", (1, -1, 0)),
    ("S", (-1, 1, 0)),
    ("s", (0, 0, 1)),
    ("Hz", (0, 0, -1)),
    ("C", (0, 1, 1)),
    ("Wb", (1, 0, 1)),
    ("H", (1, -1, 1)),
    ("F", (-1, 1, 1)),
    ("V/s", (1, 0, -1)),
    ("A/s", (0, 1, -1)),
];

impl Unit {
    /// Dimensionless.
    pub const ONE: Unit = Unit::Known { v: 0, a: 0, s: 0 };

    /// Parses a unit symbol: `""` or `"1"` (dimensionless), `V A W J Ω ohm S s Hz C Wb H F`,
    /// `V/s`, `A/s`. Any other symbol gives [`Unit::Unknown`].
    pub fn parse(symbol: &str) -> Unit {
        let s = symbol.trim();
        if s.is_empty() || s == "1" {
            return Unit::ONE;
        }
        let s = if s.eq_ignore_ascii_case("ohm") {
            "Ω"
        } else {
            s
        };
        NAMED
            .iter()
            .find(|(n, _)| *n == s)
            .map(|&(_, (v, a, s))| Unit::Known { v, a, s })
            .unwrap_or(Unit::Unknown)
    }

    /// Display symbol: a named unit (`V`, `Ω`, `J`, …), `""` for dimensionless, `?` for
    /// unknown, otherwise a product such as `V²/A` or `V·s²`.
    pub fn symbol(&self) -> String {
        let Unit::Known { v, a, s } = *self else {
            return "?".into();
        };
        if (v, a, s) == (0, 0, 0) {
            return String::new();
        }
        if let Some((n, _)) = NAMED.iter().find(|(_, e)| *e == (v, a, s)) {
            return (*n).into();
        }
        let factor = |sym: &str, e: i32| -> String {
            match e.abs() {
                1 => sym.to_string(),
                k => format!("{sym}{}", superscript(k)),
            }
        };
        let num: Vec<String> = [("V", v), ("A", a), ("s", s)]
            .iter()
            .filter(|(_, e)| *e > 0)
            .map(|&(n, e)| factor(n, e))
            .collect();
        let den: Vec<String> = [("V", v), ("A", a), ("s", s)]
            .iter()
            .filter(|(_, e)| *e < 0)
            .map(|&(n, e)| factor(n, e))
            .collect();
        let num = if num.is_empty() {
            "1".to_string()
        } else {
            num.join("·")
        };
        match den.len() {
            0 => num,
            1 => format!("{num}/{}", den[0]),
            _ => format!("{num}/({})", den.join("·")),
        }
    }

    fn mul(self, o: Unit) -> Unit {
        match (self, o) {
            (
                Unit::Known { v, a, s },
                Unit::Known {
                    v: v2,
                    a: a2,
                    s: s2,
                },
            ) => Unit::Known {
                v: v + v2,
                a: a + a2,
                s: s + s2,
            },
            _ => Unit::Unknown,
        }
    }

    fn inv(self) -> Unit {
        match self {
            Unit::Known { v, a, s } => Unit::Known {
                v: -v,
                a: -a,
                s: -s,
            },
            Unit::Unknown => Unit::Unknown,
        }
    }

    /// `self^p`; known only if every exponent times `p` is an integer.
    fn pow(self, p: f64) -> Unit {
        let Unit::Known { v, a, s } = self else {
            return Unit::Unknown;
        };
        let scale = |e: i32| -> Option<i32> {
            let r = e as f64 * p;
            ((r - r.round()).abs() < 1e-9 && r.abs() < 1e6).then_some(r.round() as i32)
        };
        match (scale(v), scale(a), scale(s)) {
            (Some(v), Some(a), Some(s)) => Unit::Known { v, a, s },
            _ => Unit::Unknown,
        }
    }
}

fn superscript(k: i32) -> String {
    const D: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    k.to_string()
        .chars()
        .map(|c| c.to_digit(10).map_or(c, |d| D[d as usize]))
        .collect()
}

/// Result of [`evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluated {
    /// One value per time point, unit [`Self::unit`]; NaN where undefined (e.g. 0/0, a
    /// division by zero gives ±∞ which is stored as NaN, too).
    pub y: Vec<f64>,
    /// Unit of the result.
    pub unit: Unit,
}

// ---------------------------------------------------------------------------------------------
// Syntax tree
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Func {
    Abs,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Sin,
    Cos,
    Tan,
    Atan,
    Sign,
    Min,
    Max,
    Pow,
    Deriv,
    Integ,
    Avg,
    Rms,
}

impl Func {
    fn from_name(n: &str) -> Option<(Func, usize)> {
        Some(match n.to_ascii_lowercase().as_str() {
            "abs" => (Func::Abs, 1),
            "sqrt" => (Func::Sqrt, 1),
            "exp" => (Func::Exp, 1),
            "ln" => (Func::Ln, 1),
            "log10" => (Func::Log10, 1),
            "sin" => (Func::Sin, 1),
            "cos" => (Func::Cos, 1),
            "tan" => (Func::Tan, 1),
            "atan" => (Func::Atan, 1),
            "sign" => (Func::Sign, 1),
            "min" => (Func::Min, 2),
            "max" => (Func::Max, 2),
            "pow" => (Func::Pow, 2),
            "deriv" => (Func::Deriv, 1),
            "integ" => (Func::Integ, 1),
            "avg" => (Func::Avg, 1),
            "rms" => (Func::Rms, 1),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Num(f64),
    Time,
    Signal(usize),
    Neg(Box<Node>),
    Bin(char, Box<Node>, Box<Node>),
    Call(Func, Vec<Node>),
}

impl Node {
    /// True if the node holds no signal and no time (a number expression).
    fn is_const(&self) -> bool {
        match self {
            Node::Num(_) => true,
            Node::Time | Node::Signal(_) => false,
            Node::Neg(a) => a.is_const(),
            Node::Bin(_, a, b) => a.is_const() && b.is_const(),
            Node::Call(f, args) => {
                !matches!(f, Func::Deriv | Func::Integ) && args.iter().all(Node::is_const)
            }
        }
    }
}

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidParameter(format!("expression: {}", msg.into()))
}

// ---------------------------------------------------------------------------------------------
// Parser (recursive descent)
// ---------------------------------------------------------------------------------------------

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    signals: &'a [SignalRef<'a>],
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, c: char) -> bool {
        self.skip_ws();
        if self.peek() == Some(c) {
            self.pos += c.len_utf8();
            true
        } else {
            false
        }
    }

    fn expr(&mut self) -> Result<Node> {
        let mut lhs = self.term()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(op @ ('+' | '-')) => {
                    self.pos += 1;
                    let rhs = self.term()?;
                    lhs = Node::Bin(op, Box::new(lhs), Box::new(rhs));
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn term(&mut self) -> Result<Node> {
        let mut lhs = self.unary()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(op @ ('*' | '/')) => {
                    self.pos += 1;
                    let rhs = self.unary()?;
                    lhs = Node::Bin(op, Box::new(lhs), Box::new(rhs));
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn unary(&mut self) -> Result<Node> {
        if self.eat('-') {
            return Ok(Node::Neg(Box::new(self.unary()?)));
        }
        if self.eat('+') {
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Result<Node> {
        let base = self.atom()?;
        if self.eat('^') {
            // Right-associative; the exponent may carry its own sign (2^-1).
            let exp = self.unary()?;
            return Ok(Node::Bin('^', Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Node> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            None => Err(err("unexpected end")),
            Some('(') => {
                self.pos += 1;
                let e = self.expr()?;
                if !self.eat(')') {
                    return Err(err(format!(
                        "missing ')' for '(' at position {}",
                        start + 1
                    )));
                }
                Ok(e)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_alphabetic() || c == '_' => self.name(),
            Some(c) => Err(err(format!("unexpected '{c}' at position {}", start + 1))),
        }
    }

    fn number(&mut self) -> Result<Node> {
        let start = self.pos;
        let bytes = self.src.as_bytes();
        let mut i = self.pos;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        // Exponent: e/E followed by an optional sign and at least one digit.
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let mut j = i + 1;
            if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                j += 1;
            }
            if j < bytes.len() && bytes[j].is_ascii_digit() {
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                i = j;
            }
        }
        let text = &self.src[start..i];
        let mut v: f64 = text
            .parse()
            .map_err(|_| err(format!("invalid number '{text}'")))?;
        self.pos = i;
        // SI prefix directly after the number, not followed by another letter.
        if let Some(c) = self.peek() {
            let factor = match c {
                'f' => Some(1e-15),
                'p' => Some(1e-12),
                'n' => Some(1e-9),
                'u' | 'µ' | 'μ' => Some(1e-6),
                'm' => Some(1e-3),
                'k' => Some(1e3),
                'M' => Some(1e6),
                'G' => Some(1e9),
                'T' => Some(1e12),
                _ => None,
            };
            if let Some(f) = factor {
                let after = self.src[self.pos + c.len_utf8()..].chars().next();
                if !after.is_some_and(|a| a.is_alphanumeric() || a == '_') {
                    v *= f;
                    self.pos += c.len_utf8();
                }
            }
        }
        Ok(Node::Num(v))
    }

    fn name(&mut self) -> Result<Node> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        let ident = &self.src[start..self.pos];
        if self.peek() == Some('(') {
            // A signal `ident(inner)` takes precedence over a function of the same name.
            let open = self.pos;
            let close = matching_bracket(self.src, open)
                .ok_or_else(|| err(format!("missing ')' for '(' at position {}", open + 1)))?;
            let inner: String = self.src[open + 1..close]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let candidate = format!("{ident}({inner})");
            if let Some(k) = self.find_signal(&candidate) {
                self.pos = close + 1;
                return Ok(Node::Signal(k));
            }
            let Some((func, arity)) = Func::from_name(ident) else {
                return Err(err(format!("unknown signal or function '{candidate}'")));
            };
            self.pos = open + 1;
            let mut args = vec![self.expr()?];
            while self.eat(',') || self.eat(';') {
                args.push(self.expr()?);
            }
            if !self.eat(')') {
                return Err(err(format!("missing ')' after the arguments of '{ident}'")));
            }
            if args.len() != arity {
                return Err(err(format!(
                    "'{ident}' takes {arity} argument(s), got {}",
                    args.len()
                )));
            }
            return Ok(Node::Call(func, args));
        }
        if let Some(k) = self.find_signal(ident) {
            return Ok(Node::Signal(k));
        }
        match ident {
            "t" | "time" => Ok(Node::Time),
            "pi" => Ok(Node::Num(std::f64::consts::PI)),
            _ => Err(err(format!("unknown name '{ident}'"))),
        }
    }

    /// Index of the signal named `name`: exact match, else the unique case-insensitive match
    /// (both ignoring whitespace in the signal name).
    fn find_signal(&self, name: &str) -> Option<usize> {
        let norm = |s: &str| -> String { s.chars().filter(|c| !c.is_whitespace()).collect() };
        if let Some(k) = self.signals.iter().position(|s| norm(s.name) == name) {
            return Some(k);
        }
        let lower = name.to_lowercase();
        let mut hits = self
            .signals
            .iter()
            .enumerate()
            .filter(|(_, s)| norm(s.name).to_lowercase() == lower);
        match (hits.next(), hits.next()) {
            (Some((k, _)), None) => Some(k),
            _ => None,
        }
    }
}

/// Byte index of the `)` that closes the `(` at byte index `open`.
fn matching_bracket(src: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in src[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse(expr: &str, signals: &[SignalRef]) -> Result<Node> {
    if expr.trim().is_empty() {
        return Err(err("empty"));
    }
    let mut p = Parser {
        src: expr,
        pos: 0,
        signals,
    };
    let node = p.expr()?;
    p.skip_ws();
    if let Some(c) = p.peek() {
        return Err(err(format!("unexpected '{c}' at position {}", p.pos + 1)));
    }
    Ok(node)
}

// ---------------------------------------------------------------------------------------------
// Units
// ---------------------------------------------------------------------------------------------

fn unit_of(n: &Node, signals: &[SignalRef]) -> Unit {
    match n {
        Node::Num(_) => Unit::ONE,
        Node::Time => Unit::Known { v: 0, a: 0, s: 1 },
        Node::Signal(k) => Unit::parse(signals[*k].unit),
        Node::Neg(a) => unit_of(a, signals),
        Node::Bin(op, a, b) => {
            let (ua, ub) = (unit_of(a, signals), unit_of(b, signals));
            match op {
                '+' | '-' => same_unit(a, ua, b, ub),
                '*' => ua.mul(ub),
                '/' => ua.mul(ub.inv()),
                _ => power_unit(ua, b),
            }
        }
        Node::Call(f, args) => {
            let u0 = unit_of(&args[0], signals);
            match f {
                Func::Abs | Func::Avg | Func::Rms => u0,
                Func::Sqrt => u0.pow(0.5),
                Func::Min | Func::Max => {
                    let u1 = unit_of(&args[1], signals);
                    same_unit(&args[0], u0, &args[1], u1)
                }
                Func::Pow => power_unit(u0, &args[1]),
                Func::Deriv => u0.mul(Unit::Known { v: 0, a: 0, s: -1 }),
                Func::Integ => u0.mul(Unit::Known { v: 0, a: 0, s: 1 }),
                Func::Sign => Unit::ONE,
                // Transcendental functions need a dimensionless argument; a number argument
                // may stand for a quantity, so only a signal-free dimensionless one is known.
                _ => {
                    if u0 == Unit::ONE {
                        Unit::ONE
                    } else {
                        Unit::Unknown
                    }
                }
            }
        }
    }
}

/// Unit of `a ± b`: a bare number adopts the other side's unit; different units are unknown.
fn same_unit(a: &Node, ua: Unit, b: &Node, ub: Unit) -> Unit {
    if a.is_const() {
        ub
    } else if b.is_const() || ua == ub {
        ua
    } else {
        Unit::Unknown
    }
}

fn power_unit(base: Unit, exp: &Node) -> Unit {
    if base == Unit::ONE {
        return Unit::ONE;
    }
    if exp.is_const() {
        let p = eval_scalar(exp);
        if p.is_finite() {
            return base.pow(p);
        }
    }
    Unit::Unknown
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

enum Val {
    Scalar(f64),
    Series(Vec<f64>),
}

impl Val {
    fn into_series(self, n: usize) -> Vec<f64> {
        match self {
            Val::Scalar(v) => vec![v; n],
            Val::Series(y) => y,
        }
    }
}

fn eval_scalar(n: &Node) -> f64 {
    match eval(n, &[], &[]) {
        Val::Scalar(v) => v,
        Val::Series(y) => y.first().copied().unwrap_or(f64::NAN),
    }
}

fn map1(v: Val, f: impl Fn(f64) -> f64) -> Val {
    match v {
        Val::Scalar(x) => Val::Scalar(f(x)),
        Val::Series(mut y) => {
            y.iter_mut().for_each(|x| *x = f(*x));
            Val::Series(y)
        }
    }
}

fn map2(a: Val, b: Val, f: impl Fn(f64, f64) -> f64) -> Val {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => Val::Scalar(f(x, y)),
        (Val::Series(mut x), Val::Scalar(y)) => {
            x.iter_mut().for_each(|v| *v = f(*v, y));
            Val::Series(x)
        }
        (Val::Scalar(x), Val::Series(mut y)) => {
            y.iter_mut().for_each(|v| *v = f(x, *v));
            Val::Series(y)
        }
        (Val::Series(mut x), Val::Series(y)) => {
            x.iter_mut().zip(&y).for_each(|(v, w)| *v = f(*v, *w));
            Val::Series(x)
        }
    }
}

fn eval(n: &Node, t: &[f64], signals: &[SignalRef]) -> Val {
    match n {
        Node::Num(v) => Val::Scalar(*v),
        Node::Time => Val::Series(t.to_vec()),
        Node::Signal(k) => Val::Series(signals[*k].y[..t.len()].to_vec()),
        Node::Neg(a) => map1(eval(a, t, signals), |x| -x),
        Node::Bin(op, a, b) => {
            let (va, vb) = (eval(a, t, signals), eval(b, t, signals));
            match op {
                '+' => map2(va, vb, |x, y| x + y),
                '-' => map2(va, vb, |x, y| x - y),
                '*' => map2(va, vb, |x, y| x * y),
                '/' => map2(va, vb, |x, y| x / y),
                _ => map2(va, vb, f64::powf),
            }
        }
        Node::Call(f, args) => {
            let a = eval(&args[0], t, signals);
            match f {
                Func::Abs => map1(a, f64::abs),
                Func::Sqrt => map1(a, f64::sqrt),
                Func::Exp => map1(a, f64::exp),
                Func::Ln => map1(a, f64::ln),
                Func::Log10 => map1(a, f64::log10),
                Func::Sin => map1(a, f64::sin),
                Func::Cos => map1(a, f64::cos),
                Func::Tan => map1(a, f64::tan),
                Func::Atan => map1(a, f64::atan),
                Func::Sign => map1(a, |x| {
                    if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else {
                        x // 0 or NaN
                    }
                }),
                Func::Min => map2(a, eval(&args[1], t, signals), f64::min),
                Func::Max => map2(a, eval(&args[1], t, signals), f64::max),
                Func::Pow => map2(a, eval(&args[1], t, signals), f64::powf),
                Func::Deriv => Val::Series(derivative(t, &a.into_series(t.len()))),
                Func::Integ => Val::Series(cumulative_integral(t, &a.into_series(t.len()))),
                Func::Avg => {
                    let y = a.into_series(t.len());
                    Val::Scalar(full_stats(t, &y).map_or(f64::NAN, |s| s.mean))
                }
                Func::Rms => {
                    let y = a.into_series(t.len());
                    Val::Scalar(full_stats(t, &y).map_or(f64::NAN, |s| s.rms))
                }
            }
        }
    }
}

fn full_stats(t: &[f64], y: &[f64]) -> Option<WindowStats> {
    let (t0, t1) = (*t.first()?, *t.last()?);
    window_stats(t, y, t0, t1)
}

/// dy/dt per sample: central difference (y_(k+1) − y_(k−1)) / (t_(k+1) − t_(k−1)), one-sided
/// at the ends; NaN where the two time points coincide.
fn derivative(t: &[f64], y: &[f64]) -> Vec<f64> {
    let n = t.len();
    (0..n)
        .map(|k| {
            if n < 2 {
                return f64::NAN;
            }
            let (i, j) = (k.saturating_sub(1), (k + 1).min(n - 1));
            let dt = t[j] - t[i];
            if dt > 0.0 {
                (y[j] - y[i]) / dt
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Cumulative trapezoidal integral ∫_(t_0)^(t_k) y dt per sample; a non-finite segment adds
/// nothing (the integral continues across a gap).
fn cumulative_integral(t: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(t.len());
    let mut acc = 0.0;
    for k in 0..t.len() {
        if k > 0 {
            let seg = 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1]);
            if seg.is_finite() {
                acc += seg;
            }
        }
        out.push(acc);
    }
    out
}

/// Checks `expr` against the signal names and returns the unit of its result, without
/// evaluating it. Errors ([`Error::InvalidParameter`], text starting with `expression:`) for
/// a syntax error, an unknown name or a wrong argument count.
pub fn expression_unit(expr: &str, signals: &[SignalRef]) -> Result<Unit> {
    let node = parse(expr, signals)?;
    Ok(unit_of(&node, signals))
}

/// Evaluates `expr` at every time point of `t` (s, non-decreasing). Every signal must have at
/// least `t.len()` samples. Non-finite results are stored as NaN. Errors like
/// [`expression_unit`], and if a signal is shorter than `t`.
pub fn evaluate(expr: &str, t: &[f64], signals: &[SignalRef]) -> Result<Evaluated> {
    if let Some(s) = signals.iter().find(|s| s.y.len() < t.len()) {
        return Err(Error::InvalidParameter(format!(
            "signal {} has {} samples, the time base {}",
            s.name,
            s.y.len(),
            t.len()
        )));
    }
    let node = parse(expr, signals)?;
    let unit = unit_of(&node, signals);
    let mut y = eval(&node, t, signals).into_series(t.len());
    y.iter_mut().for_each(|v| {
        if !v.is_finite() {
            *v = f64::NAN;
        }
    });
    Ok(Evaluated { y, unit })
}

// ---------------------------------------------------------------------------------------------
// Window statistics
// ---------------------------------------------------------------------------------------------

/// Statistics of the linear interpolation of a sampled signal over a time window, see
/// [`window_stats`]. Values in the unit of the signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowStats {
    /// Time-weighted mean (1/T)·∫y dt over the finite segments.
    pub mean: f64,
    /// RMS √((1/T)·∫y² dt) over the finite segments.
    pub rms: f64,
    /// Lowest value in the window (samples and the interpolated window ends).
    pub min: f64,
    /// Highest value in the window.
    pub max: f64,
    /// Duration T in s of the finite segments the mean and RMS cover.
    pub duration: f64,
}

/// Mean, RMS, minimum and maximum of the piecewise-linear interpolation of `(t, y)` (t in s,
/// non-decreasing) over the window `[t0, t1]` (clipped to the samples; the ends are swapped if
/// `t1 < t0`). Each linear segment from `a` to `b` of length `h` adds exactly `h·(a+b)/2` to
/// ∫y dt and `h·(a²+ab+b²)/3` to ∫y² dt; segments with a non-finite end are skipped. `None` if
/// the window holds no finite segment of positive length (min and max of a zero-length window
/// are not reported either).
pub fn window_stats(t: &[f64], y: &[f64], t0: f64, t1: f64) -> Option<WindowStats> {
    let n = t.len().min(y.len());
    if n < 2 || !t0.is_finite() || !t1.is_finite() {
        return None;
    }
    let (t, y) = (&t[..n], &y[..n]);
    let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let lo = lo.max(t[0]);
    let hi = hi.min(t[n - 1]);
    if hi <= lo {
        return None;
    }
    let at = |x: f64| super::waveform::interpolate_linear(t, y, x);
    // Points of the window: the interpolated start, the inner samples, the interpolated end.
    let first = t.partition_point(|&v| v <= lo);
    let last = t.partition_point(|&v| v < hi);
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(last.saturating_sub(first) + 2);
    pts.push((lo, at(lo).unwrap_or(f64::NAN)));
    pts.extend((first..last).map(|k| (t[k], y[k])));
    pts.push((hi, at(hi).unwrap_or(f64::NAN)));
    let (mut s1, mut s2, mut dur) = (0.0, 0.0, 0.0);
    let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
    for w in pts.windows(2) {
        let ((ta, a), (tb, b)) = (w[0], w[1]);
        let h = tb - ta;
        if !(a.is_finite() && b.is_finite()) || h <= 0.0 {
            continue;
        }
        s1 += h * (a + b) / 2.0;
        s2 += h * (a * a + a * b + b * b) / 3.0;
        dur += h;
        mn = mn.min(a).min(b);
        mx = mx.max(a).max(b);
    }
    if dur <= 0.0 {
        return None;
    }
    Some(WindowStats {
        mean: s1 / dur,
        rms: (s2 / dur).max(0.0).sqrt(),
        min: mn,
        max: mx,
        duration: dur,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};

    fn sig<'a>(name: &'a str, unit: &'a str, y: &'a [f64]) -> SignalRef<'a> {
        SignalRef { name, unit, y }
    }

    #[test]
    fn difference_quotient_and_scaling_of_signals() {
        // Hand values: V(out) = [5, 6, 7], V(out_n) = [1, 2, 4], I(V_1) = [2, -3, 0.5] A.
        let t = [0.0, 1e-6, 2e-6];
        let (a, b, i) = ([5.0, 6.0, 7.0], [1.0, 2.0, 4.0], [2.0, -3.0, 0.5]);
        let s = [
            sig("V(out)", "V", &a),
            sig("V(out_n)", "V", &b),
            sig("I(V_1)", "A", &i),
        ];
        let d = evaluate("V(out) - V(out_n)", &t, &s).unwrap();
        assert_eq!(d.y, vec![4.0, 4.0, 3.0]);
        assert_eq!(d.unit.symbol(), "V");
        let r = evaluate("V(out) / I(V_1)", &t, &s).unwrap();
        assert_eq!(r.y, vec![2.5, -2.0, 14.0]);
        assert_eq!(r.unit.symbol(), "Ω");
        let k = evaluate("I(V_1) * 10", &t, &s).unwrap();
        assert_eq!(k.y, vec![20.0, -30.0, 5.0]);
        assert_eq!(k.unit.symbol(), "A");
        let p = evaluate("V(out)*I(V_1)", &t, &s).unwrap();
        assert_eq!(p.unit.symbol(), "W");
        // Case-insensitive and spaced names, ';' separator.
        let m = evaluate("max(v( out ); 6.5)", &t, &s).unwrap();
        assert_eq!(m.y, vec![6.5, 6.5, 7.0]);
    }

    #[test]
    fn precedence_prefixes_and_constants() {
        let t = [0.0, 1.0];
        let n = |e: &str| evaluate(e, &t, &[]).unwrap().y[0];
        assert_eq!(n("2 + 3 * 4 ^ 2"), 50.0);
        assert_eq!(n("-2^2"), -4.0);
        assert_eq!(n("2^3^2"), 512.0);
        assert_eq!(n("2^-1"), 0.5);
        assert_eq!(n("(1 + 2) * 3"), 9.0);
        assert_eq!(n("10k"), 10e3);
        assert_eq!(n("2m"), 2e-3);
        assert_eq!(n("4.7u"), 4.7e-6);
        assert_eq!(n("1.5e-3"), 1.5e-3);
        assert_eq!(n("1e3k"), 1e6);
        assert_eq!(n("pi"), PI);
        assert_eq!(n("pow(3, 2)"), 9.0);
        assert_eq!(n("abs(-3) + sign(-2)"), 2.0);
        // 1/0 is stored as NaN.
        assert!(n("1/0").is_nan());
    }

    #[test]
    fn errors_name_the_problem() {
        let t = [0.0];
        let msg = |e: &str| evaluate(e, &t, &[]).unwrap_err().to_string();
        assert!(msg("V(x)").contains("unknown signal or function 'V(x)'"));
        assert!(msg("foo").contains("unknown name 'foo'"));
        assert!(msg("1 +").contains("unexpected end"));
        assert!(msg("(1").contains("missing ')'"));
        assert!(msg("min(1)").contains("takes 2 argument(s), got 1"));
        assert!(msg("1 2").contains("unexpected '2'"));
        assert!(msg("").contains("empty"));
    }

    #[test]
    fn units_of_derived_quantities() {
        let y = [1.0];
        let s = [
            sig("V(a)", "V", &y),
            sig("I(L)", "A", &y),
            sig("P(t)", "W", &y),
        ];
        let u = |e: &str| expression_unit(e, &s).unwrap().symbol();
        assert_eq!(u("V(a)*I(L)*t"), "J");
        assert_eq!(u("deriv(I(L))"), "A/s");
        assert_eq!(u("integ(P(t))"), "J");
        assert_eq!(u("V(a)/deriv(I(L))"), "H");
        assert_eq!(u("V(a)^2"), "V²");
        assert_eq!(u("V(a)^2/P(t)"), "Ω");
        assert_eq!(u("sqrt(V(a)^2)"), "V");
        assert_eq!(u("V(a)/I(L)^2"), "V/A²");
        assert_eq!(u("V(a) + 1"), "V");
        assert_eq!(u("V(a) + I(L)"), "?");
        assert_eq!(u("sin(V(a))"), "?");
        assert_eq!(u("sin(2*pi*50*t)"), "?");
        assert_eq!(u("cos(1)"), "");
        assert_eq!(u("V(a)/V(a)"), "");
        assert_eq!(u("1/t"), "Hz");
        assert_eq!(u("rms(I(L))"), "A");
        assert_eq!(Unit::parse("ohm").symbol(), "Ω");
        assert_eq!(Unit::parse("furlong"), Unit::Unknown);
    }

    #[test]
    fn window_stats_of_a_sine_match_the_closed_form() {
        // y = A·sin(ωt) + c over one period: mean c, RMS √(c² + A²/2), min c − A, max c + A.
        // Linear interpolation error of the integrals is O(h²): N = 20 000 → < 1e-7 relative.
        let (amp, c, f) = (3.0, 0.5, 50.0);
        let n = 20_000;
        let t: Vec<f64> = (0..=n).map(|k| k as f64 / (n as f64 * f)).collect();
        let y: Vec<f64> = t.iter().map(|&t| amp * (TAU * f * t).sin() + c).collect();
        let s = window_stats(&t, &y, 0.0, 1.0 / f).unwrap();
        assert!((s.mean - c).abs() < 1e-7, "mean {}", s.mean);
        let rms = (c * c + amp * amp / 2.0).sqrt();
        assert!((s.rms - rms).abs() < 1e-6 * rms, "rms {}", s.rms);
        assert!((s.max - (c + amp)).abs() < 1e-6);
        assert!((s.min - (c - amp)).abs() < 1e-6);
        assert!((s.duration - 1.0 / f).abs() < 1e-15);
        // The same through the expression functions.
        let sigs = [sig("V(x)", "V", &y)];
        let r = evaluate("rms(V(x))", &t, &sigs).unwrap();
        assert!((r.y[7] - rms).abs() < 1e-6 * rms);
        assert_eq!(r.unit.symbol(), "V");
        let m = evaluate("avg(V(x))", &t, &sigs).unwrap();
        assert!((m.y[0] - c).abs() < 1e-7);
    }

    #[test]
    fn window_stats_of_a_ramp_are_exact_on_partial_windows() {
        // y = t on [0, 10] sampled at integers; window [2.5, 6.5]: mean 4.5,
        // ∫t² dt / 4 = (6.5³ − 2.5³)/12 → RMS exact for the linear interpolation.
        let t: Vec<f64> = (0..=10).map(f64::from).collect();
        let s = window_stats(&t, &t, 6.5, 2.5).unwrap();
        assert!((s.mean - 4.5).abs() < 1e-12);
        let rms = ((6.5f64.powi(3) - 2.5f64.powi(3)) / 12.0).sqrt();
        assert!((s.rms - rms).abs() < 1e-12);
        assert_eq!((s.min, s.max), (2.5, 6.5));
        assert!(window_stats(&t, &t, 3.0, 3.0).is_none());
        assert!(window_stats(&t, &t, 20.0, 30.0).is_none());
        // A NaN sample removes its two segments from the window.
        let mut y = t.clone();
        y[5] = f64::NAN;
        let g = window_stats(&t, &y, 0.0, 10.0).unwrap();
        assert_eq!(g.duration, 8.0);
    }

    #[test]
    fn derivative_and_integral_of_a_sine_match_the_closed_form() {
        // d/dt sin(ωt) = ω·cos(ωt); ∫_0^t cos(ωτ) dτ = sin(ωt)/ω. Central differences and the
        // trapezoidal rule are second order: N = 10 000 per period → relative error < 1e-6.
        let f = 1e3;
        let w = TAU * f;
        let n = 10_000;
        let t: Vec<f64> = (0..=n).map(|k| k as f64 / (n as f64 * f)).collect();
        let s: Vec<f64> = t.iter().map(|&t| (w * t).sin()).collect();
        let c: Vec<f64> = t.iter().map(|&t| (w * t).cos()).collect();
        let sigs = [sig("V(s)", "V", &s), sig("V(c)", "V", &c)];
        let d = evaluate("deriv(V(s))", &t, &sigs).unwrap();
        for (k, (dy, ck)) in d.y.iter().zip(&c).enumerate().take(n).skip(1) {
            assert!((dy - w * ck).abs() < 1e-6 * w, "k {k}");
        }
        let i = evaluate("integ(V(c))", &t, &sigs).unwrap();
        for (k, (iy, sk)) in i.y.iter().zip(&s).enumerate() {
            assert!((iy - sk / w).abs() < 1e-6 / w, "k {k}");
        }
        assert_eq!(i.unit.symbol(), "Wb");
        // Repeated time point (switching event): the derivative there is undefined.
        let t2 = [0.0, 1.0, 1.0, 1.0, 2.0];
        let y2 = [0.0, 1.0, 1.0, 5.0, 5.0];
        let d2 = evaluate("deriv(V(s))", &t2, &[sig("V(s)", "V", &y2)]).unwrap();
        assert!(d2.y[2].is_nan());
        assert_eq!(d2.y[0], 1.0);
    }

    #[test]
    fn time_and_unit_symbols() {
        let t = [0.0, 0.5, 1.0];
        let r = evaluate("2*t + 1", &t, &[]).unwrap();
        assert_eq!(r.y, vec![1.0, 2.0, 3.0]);
        assert_eq!(r.unit.symbol(), "s");
        assert_eq!(
            Unit::Known { v: 2, a: 0, s: -1 }.symbol(),
            "V²/s",
            "composite unit"
        );
        assert_eq!(Unit::Known { v: 0, a: -1, s: -2 }.symbol(), "1/(A·s²)");
        assert_eq!(Unit::Known { v: 1, a: 0, s: 2 }.symbol(), "V·s²");
    }
}
