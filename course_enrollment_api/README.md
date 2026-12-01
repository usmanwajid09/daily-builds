# Course Enrollment API

A small in-memory Flask REST API for course enrollment: courses with a
seat capacity, enroll (or waitlist when full), drop (promotes the first
waitlisted student), and a per-student schedule.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/courses` | Create a course (`code`, `title`, `capacity`); code unique, case-insensitive |
| GET | `/courses` | List courses with enrolled/waitlist rosters |
| GET | `/courses/<id>` | Get one course |
| DELETE | `/courses/<id>` | Delete a course |
| POST | `/students` | Register a student (`name`, `email`); email unique, case-insensitive |
| GET | `/students` | List students |
| GET | `/students/<id>` | Get one student |
| POST | `/courses/<id>/enroll` | Enroll (`student_id`); returns `enrolled` or `waitlisted` with position |
| POST | `/courses/<id>/drop` | Drop (`student_id`); promotes the first waitlisted student |
| GET | `/students/<id>/schedule` | The student's enrolled and waitlisted courses |

Bad input returns `400` with a clear message, duplicate codes/emails and
double enrollment return `409`, dropping a student who is neither enrolled
nor waitlisted returns `404`, as do unknown ids.

## Run the demo

```bash
python course_enrollment_api/demo.py
```

## Example output

```
Created course #1: CS4031 — Compiler Construction (capacity 2)
Registered student #1: Usman Wajid (l236038@lhr.nu.edu.pk)
Registered student #2: Ayesha Khan (ayesha@example.com)
Registered student #3: Bilal Ahmed (bilal@example.com)
Usman Wajid: enrolled
Ayesha Khan: enrolled
Bilal Ahmed: waitlisted (waitlist position 1)
Course now: 2 enrolled, 1 waitlisted, 0 seat(s) left
Dropped Usman Wajid; promoted student id 3 from the waitlist
Enrolled now: Ayesha Khan, Bilal Ahmed
Bilal's schedule: 1 enrolled, 0 waitlisted — CS4031
```

## Tests

```bash
python -m pytest tests/test_course_enrollment_api.py -q
```

9 tests: creation and validation, duplicate code/email 409s, enroll to
full then waitlist, duplicate enrollment 409, drop promotes the first
waitlisted student, dropping a waitlisted student, dropping a
non-enrolled student 404, per-student schedule, course deletion.
