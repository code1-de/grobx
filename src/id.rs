//! The ids a run numbers its items by, each a type of its own over u32, so
//! that an id of one kind cannot stand where another kind belongs.
//! `u32::MAX` marks no item. The crate numbers its items; a trace reads
//! their ids, and a caller of the field contract numbers its dense rows'
//! columns by `MonoId::from_raw`, or as `u16` (`Column`).

use std::fmt;

use crate::narrow::{self, Narrow, Size};

macro_rules! ids {
    ($($(#[$attr:meta])* $vis:vis $name:ident;)*) => {$(
        $(#[$attr])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        $vis struct $name(u32);

        #[allow(dead_code, reason = "every id has the same methods, and not every id calls each")]
        impl $name {
            /// The mark of no item.
            pub(crate) const NONE: $name = $name(u32::MAX);

            /// The id of the item a collection gains when it holds `n`
            /// (`narrow::id`).
            pub(crate) fn new(n: usize) -> Result<$name, Size> {
                narrow::id(n).map($name)
            }

            /// The id of index `i`, below a count that `new` numbered.
            #[inline]
            pub(crate) fn at(i: usize) -> $name {
                $name(i.narrow())
            }

            /// The id as an index.
            #[inline]
            #[must_use]
            $vis fn index(self) -> usize {
                self.0 as usize
            }

            /// The u32 that holds the id, where it is packed with other bits.
            #[inline]
            #[must_use]
            $vis fn raw(self) -> u32 {
                self.0
            }

            /// The id the u32 `raw` holds.
            #[inline]
            #[must_use]
            $vis fn from_raw(raw: u32) -> $name {
                $name(raw)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    )*};
}

ids! {
    /// A monomial: its id in a monomial table, its column in a matrix, or
    /// its coordinate over a staircase.
    pub MonoId;
    /// A basis element, numbered in the order the basis made it.
    pub ElementId;
    /// A row of a matrix, numbered in the order of its rows.
    pub RowId;
    /// A row a reduction made, numbered in the order made.
    pub(crate) MadeId;
    /// A row the cofactor tracking kept, numbered in the order kept.
    pub(crate) KeepId;
    /// A monomial of a staircase's border, numbered by increasing source
    /// order.
    pub(crate) BorderId;
}

/// A column of a sparse row as the row stores it: a `MonoId`, or a `u16`
/// where every column of the row lies below 2^16. The row operations of
/// the field contract read either (`field::Field::load`).
pub trait Column: Copy + fmt::Debug + Send + Sync + 'static {
    /// The column as an index.
    fn column(self) -> usize;

    /// The column of index `i`, which the type holds.
    fn of(i: usize) -> Self;
}

impl Column for MonoId {
    #[inline]
    fn column(self) -> usize {
        self.index()
    }

    #[inline]
    fn of(i: usize) -> MonoId {
        MonoId::at(i)
    }
}

impl Column for u16 {
    #[inline]
    fn column(self) -> usize {
        usize::from(self)
    }

    #[inline]
    fn of(i: usize) -> u16 {
        i.narrow()
    }
}

/// Where a row of a matrix comes from: the basis element `element` times the
/// monomial `multiplier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSource {
    /// A basis element.
    pub element: ElementId,
    /// A monomial of the run's table.
    pub multiplier: MonoId,
}

/// Where the pivot of a column is: a row of the matrix, or a row the
/// reduction made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pivot {
    None,
    Row(RowId),
    New(MadeId),
}

impl Pivot {
    /// Whether the column has no pivot.
    #[inline]
    pub(crate) fn is_none(self) -> bool {
        match self {
            Pivot::None => true,
            Pivot::Row(_) | Pivot::New(_) => false,
        }
    }

    /// Whether the pivot is a row the reduction made.
    #[inline]
    pub(crate) fn is_new(self) -> bool {
        match self {
            Pivot::New(_) => true,
            Pivot::None | Pivot::Row(_) => false,
        }
    }

    /// Whether the pivot is a row the reduction made once it had made
    /// `made` rows: made row `made` or a later one.
    #[inline]
    pub(crate) fn made_since(self, made: usize) -> bool {
        match self {
            Pivot::New(k) => k.index() >= made,
            Pivot::None | Pivot::Row(_) => false,
        }
    }
}
