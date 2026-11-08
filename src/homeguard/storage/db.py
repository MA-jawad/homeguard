"""Database: who we know, their (encrypted) embeddings, events, visits, cameras and guests.

SQLite through SQLAlchemy 2.0 ORM: one file under ~/hg-data/db, no server to run, and the same
models move to Postgres later (phase 9) by changing the URL.

Tables:
- cameras:    id, name, role (e.g. "door").
- persons:    everyone with a name: family (kind "family") or guests (kind "guest"); consent noted.
- guests:     one row per guest permission: relationship, valid_from, expires_at, which event created it.
- embeddings: face/body vectors, ENCRYPTED (storage/crypto.py). person_id NULL = "pending": taken from
              an unknown person's event, waiting for the owner's decision; purged after a few days.
- events:     every alert, with snapshot/clip paths and the owner's decision (intruder / guest / ...).
- visits:     a known person's presence on a camera from first to last sighting (for "who came today").
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import (DateTime, Float, ForeignKey, Integer, LargeBinary, String, create_engine, delete, event,
                        func, select)
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from homeguard.storage.crypto import EmbeddingCipher


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    role: Mapped[str] = mapped_column(String(32), default="")  # "door" = face recognition runs here


class Person(Base):
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    kind: Mapped[str] = mapped_column(String(16))  # "family" | "guest"
    created_at: Mapped[datetime] = mapped_column(DateTime)
    consent_note: Mapped[str] = mapped_column(String(500), default="")  # who agreed, when, how
    embeddings: Mapped[list[Embedding]] = relationship(back_populates="person", cascade="all, delete-orphan")
    guest_passes: Mapped[list[Guest]] = relationship(back_populates="person", cascade="all, delete-orphan")


class Guest(Base):
    __tablename__ = "guests"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id"))
    relationship_: Mapped[str] = mapped_column("relationship", String(100), default="")
    valid_from: Mapped[datetime] = mapped_column(DateTime)
    expires_at: Mapped[datetime] = mapped_column(DateTime)
    event_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    person: Mapped[Person] = relationship(back_populates="guest_passes")


class Embedding(Base):
    __tablename__ = "embeddings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id"), nullable=True)
    event_id: Mapped[str | None] = mapped_column(String(32), nullable=True)  # where a pending one came from
    kind: Mapped[str] = mapped_column(String(8))          # "face" | "body"
    vector_enc: Mapped[bytes] = mapped_column(LargeBinary)  # Fernet token, never the raw vector
    created_at: Mapped[datetime] = mapped_column(DateTime)
    person: Mapped[Person | None] = relationship(back_populates="embeddings")


class EventRow(Base):
    __tablename__ = "events"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    time: Mapped[datetime] = mapped_column(DateTime, index=True)
    camera_id: Mapped[str] = mapped_column(String(64))
    rule_id: Mapped[str] = mapped_column(String(100))
    type: Mapped[str] = mapped_column(String(32))
    severity: Mapped[str] = mapped_column(String(8))
    edge: Mapped[str] = mapped_column(String(8))
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    identity: Mapped[str | None] = mapped_column(String(200), nullable=True)
    message: Mapped[str] = mapped_column(String(500), default="")
    snapshot: Mapped[str | None] = mapped_column(String(500), nullable=True)
    clip: Mapped[str | None] = mapped_column(String(500), nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="new")  # new | intruder | guest | dismissed
    telegram_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Visit(Base):
    __tablename__ = "visits"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id"), nullable=True)  # None = unknown
    camera_id: Mapped[str] = mapped_column(String(64))
    track_id: Mapped[int] = mapped_column(Integer)
    start: Mapped[datetime] = mapped_column(DateTime)
    end: Mapped[datetime] = mapped_column(DateTime)


class LineCount(Base):
    """Daily IN/OUT totals per counting line and object class."""
    __tablename__ = "line_counts"
    day: Mapped[str] = mapped_column(String(10), primary_key=True)       # YYYY-MM-DD (local)
    camera_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    line: Mapped[str] = mapped_column(String(64), primary_key=True)
    class_name: Mapped[str] = mapped_column(String(32), primary_key=True)
    direction: Mapped[str] = mapped_column(String(3), primary_key=True)  # in | out
    count: Mapped[int] = mapped_column(Integer, default=0)


class OutboxMessage(Base):
    """A Telegram message waiting to be delivered (or delivered / given up). Survives restarts."""
    __tablename__ = "outbox"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    chat_id: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16))           # alert | clip | summary
    event_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    text: Mapped[str] = mapped_column(String(4000), default="")
    photo: Mapped[str | None] = mapped_column(String(500), nullable=True)
    video: Mapped[str | None] = mapped_column(String(500), nullable=True)
    buttons: Mapped[str | None] = mapped_column(String(1000), nullable=True)  # JSON [[["text","data"], ...]]
    status: Mapped[str] = mapped_column(String(8), default="pending", index=True)  # pending | sent | failed
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(300), nullable=True)


class Database:
    def __init__(self, path: Path | str, cipher: EmbeddingCipher | None = None) -> None:
        memory = str(path) == ":memory:"
        if not memory:
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        # Several threads use the database (camera loop's writer, Telegram outbox, dashboard, bot).
        # In memory (tests): one shared connection, or each thread would see its own empty database.
        # On disk: wait up to 30 s for a lock instead of failing with "database is locked".
        self.engine = (create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
                       if memory else create_engine(f"sqlite:///{Path(path).expanduser()}",
                                                    connect_args={"timeout": 30, "check_same_thread": False}))
        if not memory:
            @event.listens_for(self.engine, "connect")
            def _wal(dbapi_conn, _):  # write-ahead log: readers don't block the writer
                dbapi_conn.execute("PRAGMA journal_mode=WAL")
                # FULL: every commit is fsynced into the WAL before it returns, so a power cut loses no committed
                # event (NORMAL, common with WAL, may lose the last ones). It is SQLite's default here too; set
                # explicitly so a different build or a copied tuning tip cannot weaken it silently.
                dbapi_conn.execute("PRAGMA synchronous=FULL")
        Base.metadata.create_all(self.engine)
        if not memory:  # the database file's own NAME must survive a power cut too (it lives in the folder)
            from homeguard.storage.atomic import fsync_dir
            fsync_dir(Path(path).expanduser().parent)
        self.session: sessionmaker[Session] = sessionmaker(self.engine, expire_on_commit=False)
        self.cipher = cipher  # None: embeddings cannot be stored or read (and we fail loudly)

    def _cipher(self) -> EmbeddingCipher:
        if self.cipher is None:
            raise RuntimeError("no embedding key: refusing to store or read biometric vectors")
        return self.cipher

    # -- cameras, persons, guests --

    def upsert_camera(self, camera_id: str, name: str = "", role: str = "") -> None:
        with self.session.begin() as s:
            s.merge(Camera(id=camera_id, name=name, role=role))

    def add_person(self, name: str, kind: str, now: datetime, consent_note: str = "") -> int:
        if kind not in ("family", "guest"):
            raise ValueError("kind must be family or guest")
        with self.session.begin() as s:
            person = Person(name=name, kind=kind, created_at=now, consent_note=consent_note)
            s.add(person)
            s.flush()
            return person.id

    def add_guest(self, name: str, relationship: str, now: datetime, expires_at: datetime,
                  event_id: str | None = None, consent_note: str = "") -> int:
        """A guest = a person of kind "guest" + a pass with an expiry. An existing guest gets a new pass."""
        with self.session.begin() as s:
            person = s.scalar(select(Person).where(Person.name == name))
            if person is None:
                person = Person(name=name, kind="guest", created_at=now, consent_note=consent_note)
                s.add(person)
                s.flush()
            s.add(Guest(person_id=person.id, relationship_=relationship, valid_from=now,
                        expires_at=expires_at, event_id=event_id))
            return person.id

    def active_people(self, now: datetime) -> dict[int, str]:
        """Family, plus guests with a pass valid now. Expired guests are simply not in the gallery."""
        with self.session() as s:
            family = s.scalars(select(Person).where(Person.kind == "family")).all()
            guests = s.scalars(select(Person).join(Guest).where(
                Person.kind == "guest", Guest.valid_from <= now, Guest.expires_at > now)).all()
            return {p.id: p.name for p in [*family, *guests]}

    def remove_expired_guests(self, now: datetime) -> list[str]:
        """Delete guests whose every pass has expired, with their embeddings (data minimisation)."""
        removed = []
        with self.session.begin() as s:
            for person in s.scalars(select(Person).where(Person.kind == "guest")).all():
                if all(g.expires_at <= now for g in person.guest_passes):
                    removed.append(person.name)
                    s.delete(person)  # cascade removes embeddings and passes
        return removed

    # -- embeddings --

    def add_embeddings(self, vectors: list[np.ndarray], kind: str, now: datetime, person_id: int | None = None,
                       event_id: str | None = None) -> int:
        cipher = self._cipher()
        with self.session.begin() as s:
            for v in vectors:
                s.add(Embedding(person_id=person_id, event_id=event_id, kind=kind,
                                vector_enc=cipher.encrypt(v), created_at=now))
        return len(vectors)

    def attach_pending(self, event_id: str, person_id: int) -> int:
        """The owner said "allow as guest": the unknown person's pending vectors become theirs."""
        with self.session.begin() as s:
            rows = s.scalars(select(Embedding).where(Embedding.event_id == event_id,
                                                     Embedding.person_id.is_(None))).all()
            for row in rows:
                row.person_id = person_id
            return len(rows)

    def delete_pending(self, event_id: str | None = None, older_than: datetime | None = None) -> int:
        """Drop unknown people's vectors: for one event (owner said "intruder"), or all older than a date."""
        query = delete(Embedding).where(Embedding.person_id.is_(None))
        if event_id is not None:
            query = query.where(Embedding.event_id == event_id)
        if older_than is not None:
            query = query.where(Embedding.created_at < older_than)
        with self.session.begin() as s:
            return s.execute(query).rowcount

    def gallery(self, kind: str, now: datetime) -> dict[str, list[np.ndarray]]:
        """Decrypted vectors per active person (family + unexpired guests), for matching."""
        cipher = self._cipher()
        people = self.active_people(now)
        out: dict[str, list[np.ndarray]] = {}
        with self.session() as s:
            rows = s.scalars(select(Embedding).where(Embedding.kind == kind,
                                                     Embedding.person_id.in_(people))).all()
            for row in rows:
                out.setdefault(people[row.person_id], []).append(cipher.decrypt(row.vector_enc))
        return out

    # -- events and visits --

    def add_event(self, record, clip: str | None = None) -> None:
        """Store an EventRecord (events/sink.py)."""
        with self.session.begin() as s:
            s.merge(EventRow(id=record.id, time=datetime.fromisoformat(record.time), camera_id=record.camera,
                             rule_id=record.rule_id, type=record.type, severity=record.severity, edge=record.edge,
                             track_id=record.track_id, identity=record.identity, message=record.message,
                             snapshot=record.snapshot, clip=clip, latency_ms=record.latency_ms))

    def events_missing_clip(self) -> list[EventRow]:
        """Events that name a clip whose file does not exist (yet)."""
        with self.session() as s:
            rows = s.scalars(select(EventRow).where(EventRow.clip.is_not(None))).all()
        return [r for r in rows if not Path(r.clip).is_file()]

    def clear_missing_media(self) -> int:
        """Forget snapshot / clip paths whose file does not exist: an event row is written before its clip
        is finished, so a hard kill leaves rows pointing at nothing. The event itself stays."""
        cleared = 0
        with self.session.begin() as s:
            for row in s.scalars(select(EventRow).where((EventRow.clip.is_not(None)) | (EventRow.snapshot.is_not(None)))):
                for name in ("clip", "snapshot"):
                    value = getattr(row, name)
                    if value and not Path(value).is_file():
                        setattr(row, name, None)
                        cleared += 1
        return cleared

    def integrity_ok(self) -> bool:
        with self.engine.connect() as c:
            return c.exec_driver_sql("PRAGMA integrity_check").scalar() == "ok"

    def get_event(self, event_id: str) -> EventRow | None:
        with self.session() as s:
            return s.get(EventRow, event_id)

    def update_event(self, event_id: str, **fields) -> None:
        with self.session.begin() as s:
            row = s.get(EventRow, event_id)
            if row is None:
                raise KeyError(event_id)
            for k, v in fields.items():
                setattr(row, k, v)

    def record_visit(self, person_id: int | None, camera_id: str, track_id: int, seen: datetime,
                     gap: timedelta = timedelta(minutes=5)) -> None:
        """Extend the open visit of this person on this camera, or start a new one after a gap."""
        with self.session.begin() as s:
            visit = s.scalar(select(Visit).where(Visit.person_id == person_id, Visit.camera_id == camera_id)
                             .order_by(Visit.end.desc()).limit(1))
            if visit is not None and seen - visit.end <= gap:
                visit.end = max(visit.end, seen)
            else:
                s.add(Visit(person_id=person_id, camera_id=camera_id, track_id=track_id, start=seen, end=seen))

    def add_crossings(self, crossings) -> None:
        """Add counting-line crossings (events/counting.py) to the daily totals."""
        if not crossings:
            return
        with self.session.begin() as s:
            for c in crossings:
                key = (c.time.strftime("%Y-%m-%d"), c.camera, c.line, c.class_name, c.direction)
                row = s.get(LineCount, key)
                if row is None:
                    s.add(LineCount(day=key[0], camera_id=key[1], line=key[2], class_name=key[3], direction=key[4],
                                    count=1))
                else:
                    row.count += 1

    def event_counts(self, day_start: datetime, day_end: datetime) -> dict[str, int]:
        """New alerts per severity in a time range (for the daily summary)."""
        from sqlalchemy import func
        with self.session() as s:
            rows = s.execute(select(EventRow.severity, func.count()).where(
                EventRow.time >= day_start, EventRow.time < day_end, EventRow.edge == "fired")
                .group_by(EventRow.severity)).all()
            return {sev: n for sev, n in rows}

    def low_events_by_rule(self, day_start: datetime, day_end: datetime) -> dict[str, int]:
        """LOW events per rule between two times: the daily digest."""
        with self.session() as s:
            rows = s.execute(select(EventRow.rule_id, func.count()).where(
                EventRow.time >= day_start, EventRow.time < day_end, EventRow.severity == "low",
                EventRow.edge == "fired").group_by(EventRow.rule_id)).all()
        return {rule: n for rule, n in rows}

    def line_totals(self, day: str) -> list[LineCount]:
        with self.session() as s:
            return list(s.scalars(select(LineCount).where(LineCount.day == day)
                                  .order_by(LineCount.camera_id, LineCount.line, LineCount.class_name)).all())

    def list_events(self, status: str | None = None, limit: int = 100) -> list[EventRow]:
        """Newest first, optionally only one status (e.g. "review")."""
        with self.session() as s:
            q = select(EventRow).order_by(EventRow.time.desc()).limit(limit)
            if status:
                q = q.where(EventRow.status == status)
            return list(s.scalars(q).all())

    def list_people(self) -> list[dict]:
        """Names, kind and guest passes for the dashboard. Never any embedding."""
        with self.session() as s:
            out = []
            for p in s.scalars(select(Person).order_by(Person.kind, Person.name)).all():
                passes = sorted(p.guest_passes, key=lambda g: g.expires_at)
                out.append({"name": p.name, "kind": p.kind, "since": p.created_at.isoformat(timespec="minutes"),
                            "relationship": passes[-1].relationship_ if passes else "",
                            "expires": passes[-1].expires_at.isoformat(timespec="minutes") if passes else None,
                            "samples": len(p.embeddings)})
            return out

    def visits_on(self, day_start: datetime, day_end: datetime) -> list[Visit]:
        with self.session() as s:
            return list(s.scalars(select(Visit).where(Visit.start < day_end, Visit.end >= day_start)).all())
